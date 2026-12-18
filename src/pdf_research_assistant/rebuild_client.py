"""Starting and following an index rebuild from the app.

The rebuild runs rebuild.py in its own process, so it builds its settings afresh, saved sidebar choices
included, exactly as `pdf-research-rebuild` does from a terminal. This module must stay free of PaperQA imports.

One index is shared by everyone using the app, so the running rebuild is kept here, in the server process,
and not in one browser session. A reloaded page or a second browser tab then still sees it, and cannot start
a second rebuild beside it. The result of the last rebuild is kept here for the same reason, until it is
dismissed or a new rebuild starts.
"""

import json
import os
import pickle
import subprocess
import sys
import threading
import zlib
from datetime import datetime
from pathlib import Path

from pdf_research_assistant.costs import format_cost

HELPER = Path(__file__).with_name("rebuild.py")
LOG_NAME = "rebuild.log"
LOG_TAIL_LINES = 30
PDF_SUFFIX = ".pdf"
STOP_NAME = "rebuild.stop"
# The rebuild process looks for this file between PDFs; rebuild.py reads the same names.
STOP_ENV = "PDF_RESEARCH_STOP_FILE"
STOPPED_EXIT_CODE = 3
# The rebuild ended with an error before every PDF was indexed; rebuild.py returns the same code.
FAILED_EXIT_CODE = 4
# The PDF folder was missing, so nothing was built (#188). 1 is a crash and 2 an unknown library.
NO_FOLDER_EXIT_CODE = 5
# The PDF folder was there but held no PDF to index, so nothing was built (#212).
NO_PDFS_EXIT_CODE = 6
# The PDF folder disappeared while PDFs were being indexed; those already indexed are saved (#214).
FOLDER_GONE_EXIT_CODE = 7
# PDFs disappeared between the last check of the folder and PaperQA listing it, so nothing was built (#214).
PDFS_GONE_EXIT_CODE = 8
# The rebuild names the PDFs that disappeared in this file as it goes; rebuild.py reads the same names.
SKIPPED_NAME = "rebuild.skipped.json"
SKIPPED_ENV = "PDF_RESEARCH_SKIPPED_FILE"
# The rebuild writes what it really cost to this file, by kind of call; rebuild.py reads the same names.
COST_NAME = "rebuild.cost.json"
COST_ENV = "PDF_RESEARCH_COST_FILE"
# Embeddings of the passages, descriptions of images and tables, and reading the citation of a PDF the paper
# list does not name.
COST_KINDS = ("embeddings", "enrichment", "citations")
# How each kind of call is named when the estimate is compared with the usage the responses reported (#172).
PART_NAMES = {"embeddings": "Embeddings", "citations": "Reading citations", "enrichment": "Describing images and tables"}
USAGE_FIELDS = ("calls", "prompt_tokens", "completion_tokens")
COMPARISON_HEADING = "Estimate against the usage reported in each response, for the {count} this rebuild started:"
NO_ESTIMATE_HEADING = "Usage reported in each response (no estimate to compare it with):"
BILLED_NOTE = "Billed: not known: OpenAI's responses don't include it"
NOTHING_BILLED_NOTE = "Billed: nothing, as only local models were used"
# Tells LiteLLM to use the copy of its price list that comes with it instead of fetching the latest from GitHub.
LOCAL_PRICE_LIST_ENV = "LITELLM_LOCAL_MODEL_COST_MAP"
PRICE_LIST_NOTE = (
    "Each reported cost is worked out from LiteLLM's price list, applied to the tokens the responses reported."
)
# PaperQA's marker in files.zip for a PDF it could not index (bootstrap.py repeats it for the app).
FAILED_DOCUMENT_ADD_ID = "ERROR"

MISSING_LISTED_FIX = (
    "Put the PDFs back, or correct their paths in the paper list. A path is given from the PDF folder and must "
    "match exactly, capitals included."
)

_state: dict = {"run": None, "result": None}
_start_lock = threading.Lock()


def use_local_price_list(environ=os.environ) -> None:
    """Have LiteLLM use the copy of its price list that comes with it, unless the environment already says.

    lmi looks up the embedding model's size in LiteLLM's price list each time PaperQA makes the model, once for
    each PDF a rebuild indexes, and LiteLLM fetches the whole list from GitHub each time. Timed with every model
    call faked (18 Dec 2026): 20.3 seconds a PDF on a network where each fetch first waits 5 seconds on each of 4
    IPv6 addresses that never answer, and 0.3 seconds with this set. That was nearly all of the 22 to 24 seconds
    between PDFs in the full rebuilds of 3 and 16 Dec 2026 (#260). The copy is updated with each LiteLLM release.
    """
    environ.setdefault(LOCAL_PRICE_LIST_ENV, "True")


def count_pdfs(paper_dir: Path, recurse: bool = True) -> int:
    """Return how many PDFs sit in a folder, in its subfolders too unless recurse is off."""
    paths = Path(paper_dir).rglob("*") if recurse else Path(paper_dir).glob("*")
    return sum(1 for path in paths if path.suffix.lower() == PDF_SUFFIX)


def describe_missing_folder(paper_dir: Path, result: str = "the index can't be rebuilt") -> str | None:
    """Return the message naming a PDF folder that does not exist or cannot be reached, or None when it is there.

    result finishes its first sentence, saying what the missing folder stops.

    A rebuild must not start without its folder: PaperQA would find no PDFs, and so remove every PDF an index
    already holds.
    """
    # os.path.isdir says no for any error, such as a network drive that is offline, where Path.is_dir can raise.
    if os.path.isdir(paper_dir):
        return None
    return (
        f"The PDF folder “{paper_dir}” doesn't exist or can't be reached, so {result}. "
        "Reconnect the drive or synced folder it is on, or correct the library's PDF folder."
    )


def describe_none_listed(listed_count: int) -> str:
    """Return the start of a sentence saying that no PDF in the paper list is somewhere."""
    if listed_count == 1:
        return "The only PDF in the paper list is not"
    return f"None of the {listed_count} PDFs in the paper list is"


def describe_no_pdfs(paper_dir: Path, listed_count: int, recurse: bool) -> str:
    """Return the message for a PDF folder that is there but holds no PDF a rebuild would index (#212).

    A rebuild must not start then either, as PaperQA would remove every PDF an index already holds. listed_count is
    how many PDFs the paper list names, 0 when none is in use, and recurse whether subfolders are searched.
    """
    if listed_count:
        return (
            f"{describe_none_listed(listed_count)} in the PDF folder “{paper_dir}”, so the index can't be rebuilt. "
            f"{MISSING_LISTED_FIX}"
        )
    subfolders = " or its subfolders" if recurse else ""
    turn_on = "" if recurse else " If they are in subfolders, turn on Search subfolders."
    return (
        f"There are no PDFs in the PDF folder “{paper_dir}”{subfolders}, so the index can't be rebuilt. "
        "Put PDFs in it, wait for a synced folder to finish loading, or correct the library's PDF folder."
        f"{turn_on}"
    )


def describe_skipped(count: int) -> str:
    """Return the heading for the PDFs that had disappeared from the folder by the time they were to be indexed."""
    were, they_were = ("was", "it was") if count == 1 else ("were", "they were")
    return (
        f"{plural(count, 'PDF')} {were} skipped, because {they_were} no longer in the PDF folder when the rebuild "
        "came to " + ("it:" if count == 1 else "them:")
    )


def describe_folder_gone(paper_dir: Path, left: int) -> str:
    """Return the message for a PDF folder that disappeared while its PDFs were being indexed."""
    return (
        f"The PDF folder “{paper_dir}” disappeared while the rebuild was running, so it stopped. PDFs already indexed "
        f"are saved. {plural(left, 'PDF')} {'is' if left == 1 else 'are'} not indexed yet. Reconnect the drive or "
        "synced folder it is on, then rebuild again to carry on."
    )


def describe_pdfs_gone(count: int) -> str:
    """Return the message for PDFs that disappeared between the last check of the folder and PaperQA listing it.

    PaperQA would remove them from the index, and a synced folder that is reloading can lose its PDFs for a moment.
    """
    return (
        f"{plural(count, 'PDF')} disappeared from the PDF folder as the rebuild was starting, so it stopped before "
        "removing anything from the index. If a synced folder is still loading, wait for it to finish, then "
        "rebuild again. If you deleted them, rebuild again to take them out of the index."
    )


def log_path(index_dir: Path) -> Path:
    """Return where a rebuild writes its output: beside the index folders, replaced by each rebuild."""
    return Path(index_dir).parent / LOG_NAME


def stop_path(index_dir: Path) -> Path:
    """Return the file whose presence asks a running rebuild to stop: beside the log."""
    return Path(index_dir).parent / STOP_NAME


def cost_path(index_dir: Path) -> Path:
    """Return where a rebuild writes what it cost: beside the log, replaced by each rebuild."""
    return Path(index_dir).parent / COST_NAME


def skipped_path(index_dir: Path) -> Path:
    """Return where a rebuild names the PDFs that disappeared before it came to them: beside the log."""
    return Path(index_dir).parent / SKIPPED_NAME


def read_skipped(path: Path) -> list[str]:
    """Return the PDFs a rebuild has named as disappeared so far, or none when there is no list that can be read,
    such as one being written at that moment."""
    try:
        names = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return names if isinstance(names, list) and all(isinstance(name, str) for name in names) else []


def empty_costs() -> dict[str, float]:
    return dict.fromkeys(COST_KINDS, 0.0)


def empty_usage() -> dict[str, dict[str, int]]:
    return {kind: dict.fromkeys(USAGE_FIELDS, 0) for kind in COST_KINDS}


def read_cost(path: Path) -> dict[str, float] | None:
    """Return what a rebuild cost by kind of call, or None when it wrote no usable record, as after a crash."""
    try:
        costs = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(costs, dict) or not all(isinstance(costs.get(kind), int | float) for kind in COST_KINDS):
        return None
    return {kind: float(costs[kind]) for kind in COST_KINDS}


def read_comparison(path: Path) -> dict | None:
    """Return the usage a rebuild's responses reported, by kind of call, and the estimate for the PDFs it started
    (None when there was none), or None when the rebuild wrote no usable record of its usage."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    usage = record.get("usage") if isinstance(record, dict) else None
    if not isinstance(usage, dict) or not all(
        isinstance(usage.get(kind), dict) and all(isinstance(usage[kind].get(field), int) for field in USAGE_FIELDS)
        for kind in COST_KINDS
    ):
        return None
    estimate = record.get("estimate")
    return {"usage": usage, "estimate": estimate if isinstance(estimate, dict) else None}


def plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def describe_difference(estimated: float, reported: float) -> str:
    """Say how far an estimate is from what was reported, as a share of what was reported."""
    percent = round((estimated - reported) / reported * 100)
    if percent > 0:
        return f"{percent}% over"
    if percent < 0:
        return f"{-percent}% under"
    return "about the same"


def describe_estimated_part(part: dict) -> str:
    if part["tokens"] is None:
        return "estimated tokens not known"
    if not part["tokens"]:
        return "estimated none"
    cost = "cost not known" if part["cost"] is None else format_cost(part["cost"])
    return f"estimated {part['tokens']:,} tokens ({cost})"


def describe_part(kind: str, estimated: dict | None, usage: dict, cost: float) -> str:
    """Compare one kind of call: the estimate's tokens and cost, the reported ones, and how far apart they are."""
    parts = [describe_estimated_part(estimated)] if estimated else []
    if not usage["calls"]:
        # Nothing was reported, which is not the same as 0 tokens.
        parts.append("no usage reported")
        return f"{PART_NAMES[kind]}: {', '.join(parts)}"
    tokens = usage["prompt_tokens"] + usage["completion_tokens"]
    parts.append(f"reported {plural(tokens, 'token')} in {plural(usage['calls'], 'call')} ({format_cost(cost)})")
    if estimated and estimated["tokens"] is not None and tokens:
        parts.append(describe_difference(estimated["tokens"], tokens))
    return f"{PART_NAMES[kind]}: {', '.join(parts)}"


def describe_total(costs: dict[str, float], comparison: dict) -> str:
    estimate = comparison["estimate"]
    parts = []
    estimated = None
    if estimate:
        known = [estimate[kind]["cost"] for kind in PART_NAMES]
        estimated = None if None in known else sum(known)
        parts.append("estimated cost not known" if estimated is None else f"estimated {format_cost(estimated)}")
    if not any(comparison["usage"][kind]["calls"] for kind in COST_KINDS):
        parts.append("no usage reported")
        return f"In all: {', '.join(parts)}"
    reported = sum(costs.values())
    parts.append(f"reported {format_cost(reported)}")
    if estimated is not None and reported:
        parts.append(describe_difference(estimated, reported))
    return f"In all: {', '.join(parts)}"


def describe_comparison(costs: dict[str, float], comparison: dict) -> list[str]:
    """Compare the estimate with the usage the responses reported, part by part: a heading, a line for each part
    and the total, and notes on the billed amount and on where the reported costs come from."""
    estimate = comparison["estimate"]
    heading = (
        COMPARISON_HEADING.format(count=plural(estimate["pdfs"], "PDF")) if estimate else NO_ESTIMATE_HEADING
    )
    parts = [
        describe_part(kind, estimate[kind] if estimate else None, comparison["usage"][kind], costs[kind])
        for kind in PART_NAMES
    ]
    # The estimate counts nothing for local models only: every OpenAI model the app offers has a price.
    local = estimate is not None and all(estimate[kind]["cost"] == 0 for kind in PART_NAMES)
    free = local and not any(costs.values()) and any(usage["calls"] for usage in comparison["usage"].values())
    billed = NOTHING_BILLED_NOTE if free else BILLED_NOTE
    return [heading, *parts, describe_total(costs, comparison), billed, PRICE_LIST_NOTE]


def format_comparison(costs: dict[str, float], comparison: dict) -> str:
    """Return the comparison as text for the log and the page: the heading, a list of the parts, then the note."""
    heading, *items, note = describe_comparison(costs, comparison)
    # The blank line keeps the note out of the last item of the list on the page.
    return "\n".join([heading, *(f"- {item}" for item in items), "", note])


def describe_cost(costs: dict[str, float]) -> str:
    """Say what a rebuild cost by LiteLLM's price list, in all and for embeddings and enrichment, with citations
    when they cost anything."""
    parts = [f"embeddings {format_cost(costs['embeddings'])}", f"describing images and tables {format_cost(costs['enrichment'])}"]
    if costs["citations"]:
        parts.append(f"reading citations {format_cost(costs['citations'])}")
    return f"Cost worked out from LiteLLM's price list: {format_cost(sum(costs.values()))} in all: {', '.join(parts)}."


def get_run() -> dict | None:
    """Return the rebuild that is running, or None."""
    return _state["run"]


def start(index_dir: Path, pdf_count: int) -> dict:
    """Start a rebuild, which costs money. Callers must get the user's confirmation first.

    Only one rebuild runs at a time: while one is running it is returned and nothing new starts.
    """
    with _start_lock:
        if _state["run"] is not None:
            return _state["run"]
        log = log_path(index_dir)
        log.parent.mkdir(parents=True, exist_ok=True)
        # A request left by an earlier rebuild must not stop this one before it begins.
        stop_path(index_dir).unlink(missing_ok=True)
        cost_path(index_dir).unlink(missing_ok=True)
        skipped_path(index_dir).unlink(missing_ok=True)
        with open(log, "w", encoding="utf-8") as handle:
            process = subprocess.Popen(
                # Unbuffered, so the log can be read while the rebuild runs.
                [sys.executable, "-u", str(HELPER)],
                stdout=handle,
                stderr=subprocess.STDOUT,
                # File names in the output may hold characters the console encoding cannot write.
                env=os.environ
                | {
                    "PYTHONIOENCODING": "utf-8",
                    STOP_ENV: str(stop_path(index_dir)),
                    COST_ENV: str(cost_path(index_dir)),
                    SKIPPED_ENV: str(skipped_path(index_dir)),
                },
            )
        _state["result"] = None
        _state["run"] = {
            "process": process,
            "index_dir": Path(index_dir),
            "log_path": log,
            "pdf_count": pdf_count,
            "done": 0,
            "started": datetime.now(),
        }
        return _state["run"]


def request_stop(run: dict) -> None:
    """Ask a running rebuild to stop at its next safe point: no new PDF is started, those under way are saved.

    Nothing is killed, so the index is never cut off in the middle of a write.
    """
    stop_path(run["index_dir"]).write_text("stop", encoding="utf-8")
    run["stopping"] = True


def is_stopping(run: dict) -> bool:
    return bool(run.get("stopping"))


def read_index_state(index_dir: Path) -> dict:
    """Say whether PaperQA's file list in an index can be read, and how many PDFs it holds.

    PaperQA rewrites files.zip in place, so a rebuild cut off at the wrong moment could leave it half written.
    """
    file_list = Path(index_dir) / "files.zip"
    if not file_list.exists():
        # Nothing was saved yet, so there is nothing to be damaged.
        return {"usable": True, "indexed": 0}
    try:
        files = pickle.loads(zlib.decompress(file_list.read_bytes()))
    except Exception:
        return {"usable": False, "indexed": 0}
    if not isinstance(files, dict):
        return {"usable": False, "indexed": 0}
    return {"usable": True, "indexed": sum(1 for status in files.values() if status != FAILED_DOCUMENT_ADD_ID)}


def note_progress(run: dict, done: int) -> int:
    """Record how many PDFs the index now accounts for, and return the highest count seen so far.

    The index's file list cannot be read at the moment the rebuild is writing it, which looks like 0.
    """
    run["done"] = min(max(run["done"], done), run["pdf_count"])
    return run["done"]


def progress_fraction(run: dict, done: int) -> float:
    """Return the share of PDFs done, from 0 to 1."""
    return done / run["pdf_count"] if run["pdf_count"] else 0.0


def describe_progress(run: dict, done: int) -> str:
    return f"{done} of {run['pdf_count']} PDFs done · started at {run['started']:%H:%M}"


def read_log_tail(path: Path) -> list[str]:
    """Return the last lines a rebuild wrote, or none when there is no log to read."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-LOG_TAIL_LINES:]


def collect_result() -> dict | None:
    """End the running rebuild if its process has finished, and return its result; otherwise None."""
    run = _state["run"]
    if run is None or run["process"].poll() is None:
        return None
    _state["run"] = None
    stop_path(run["index_dir"]).unlink(missing_ok=True)
    returncode = run["process"].poll()
    _state["result"] = {
        "ok": returncode == 0,
        "stopped": returncode == STOPPED_EXIT_CODE,
        "folder_missing": returncode == NO_FOLDER_EXIT_CODE,
        "no_pdfs": returncode == NO_PDFS_EXIT_CODE,
        "folder_gone": returncode == FOLDER_GONE_EXIT_CODE,
        "pdfs_gone": returncode == PDFS_GONE_EXIT_CODE,
        # The PDFs that disappeared: skipped, or what the rebuild stopped for when pdfs_gone.
        "skipped": read_skipped(skipped_path(run["index_dir"])),
        "log_path": str(run["log_path"]),
        "lines": read_log_tail(run["log_path"]),
        "index_dir": run["index_dir"],
        "index": read_index_state(run["index_dir"]),
        "cost": read_cost(cost_path(run["index_dir"])),
        "comparison": read_comparison(cost_path(run["index_dir"])),
        # How many PDFs the rebuild set out to index, so a failed one can say how many are left.
        "pdf_count": run["pdf_count"],
        # Tells this result from that of any other rebuild.
        "started": run["started"],
    }
    return _state["result"]


def get_result(index_dir: Path) -> dict | None:
    """Return how the last rebuild ended, or None when there is nothing to show for the library index_dir is in.

    Each library keeps its indexes in a folder of its own. Another library's result is kept, so it shows again once
    that library is back in use.
    """
    result = _state["result"]
    if result is None or Path(result["index_dir"]).parent != Path(index_dir).parent:
        return None
    return result


def dismiss_result(result: dict) -> None:
    """Forget a result the user has seen, in every browser tab; the result of a later rebuild is left alone."""
    if _state["result"] is not None and _state["result"]["started"] == result["started"]:
        _state["result"] = None
