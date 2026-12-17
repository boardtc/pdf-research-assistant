"""Shared helpers for starting and following exhaustive runs from the app and CLI.

Runs happen in a fresh helper process, so this module must stay free of PaperQA imports.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from pdf_research_assistant.costs import format_cost

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "exhaustive_runs"
HELPER = Path(__file__).with_name("exhaustive.py")
NOTHING_TO_SEARCH_MESSAGE = "No papers can be searched yet. Run pdf-research-rebuild first."
COST_NOTE = "The real figure may be slightly higher, because failed requests can be billed."


def request_plan(question: str) -> dict:
    """Ask the helper for the pre-run plan, which makes no API calls."""
    result = subprocess.run(
        [sys.executable, str(HELPER), "plan", question],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0 and not result.stdout.strip():
        raise RuntimeError(result.stderr.strip() or "Exhaustive helper failed.")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Invalid helper response.") from exc
    if not payload.get("ok"):
        raise RuntimeError(f"{payload.get('error_type', 'Error')}: {payload.get('error', 'Unknown error')}")
    return payload["plan"]


def can_run(plan: dict) -> bool:
    """Return whether at least one paper can be searched."""
    return plan["status_counts"].get("loadable", 0) > 0


def format_usd(amount: float) -> str:
    """Format an estimated cost to the cent, or as the app's other costs when it is below a cent."""
    return f"${amount:.2f}" if amount >= 0.01 else format_cost(amount)


def format_runtime(seconds: float) -> str:
    """Show how long a run took, in seconds below a minute."""
    return f"{seconds:.1f} seconds" if round(seconds, 1) < 60 else f"{seconds / 60:.1f} minutes"


def format_path(path: Path, markdown: bool) -> str:
    """Show a path exactly: Markdown drops a backslash before punctuation unless the path is in code formatting."""
    return f"`{path}`" if markdown else str(path)


def describe_plan(plan: dict) -> list[str]:
    """Describe the run size so the user can decide whether to pay for it."""
    ready = plan["status_counts"].get("loadable", 0)
    lines = [f"Papers in scope: {plan['paper_count']}", f"Ready to search: {ready} ({plan['chunk_count']} chunks)"]
    if ready < plan["paper_count"]:
        lines.append(f"Cannot be searched: {plan['paper_count'] - ready}. These will be listed in the report.")
    if plan.get("picture_count"):
        lines.append(
            f"Pictures sent with the passages: {plan['picture_count']}. The index was built with images and"
            " tables, so each passage goes with the pictures from its pages, which"
            f"{'' if plan.get('local') else ' cost more and'} slow the run."
        )
    if plan.get("local"):
        lines.append("Estimated cost: none, as the model runs on your computer")
        lines.append(
            "Estimated time: not known, as it depends on your computer and the model. "
            f"The model is asked about each of the {plan['chunk_count']} chunks"
        )
        return lines
    cost = plan["cost_usd"]
    if cost:
        low, high, typical = (format_usd(cost[label]) for label in ("low", "high", "typical"))
        lines.append(f"Estimated cost: {low} to {high}, typically {typical}")
    else:
        lines.append("Estimated cost: unknown")
    minutes = max(round(plan["estimated_minutes"]), 1)
    lines.append(f"Estimated time: about {minutes} minute{'' if minutes == 1 else 's'}")
    return lines


def new_run_dir() -> Path:
    """Create a separate output folder for one run, numbered if another run started in the same clock tick."""
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / name
    number = 1
    while True:
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1
            path = RUNS_DIR / f"{name}-{number}"


def start_run(question: str, output_dir: Path) -> subprocess.Popen:
    """Start a paid run. Callers must get the user's confirmation first."""
    with open(output_dir / "run.log", "w", encoding="utf-8") as log:
        return subprocess.Popen(
            [sys.executable, str(HELPER), "run", question, "--output-dir", str(output_dir), "--confirmed"],
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def count_finished_papers(output_dir: Path) -> int:
    """Return how many papers the run has saved so far."""
    results = output_dir / "results.jsonl"
    if not results.exists():
        return 0
    return len(results.read_text(encoding="utf-8").splitlines())


def read_saved_cost(output_dir: Path) -> float:
    """Return the cost of the papers saved so far, for a run that left no summary."""
    results = output_dir / "results.jsonl"
    if not results.exists():
        return 0.0
    return sum(json.loads(line)["cost_usd"] for line in results.read_text(encoding="utf-8").splitlines())


def read_summary(output_dir: Path) -> dict | None:
    """Return the finished run's summary, or None if the run did not complete."""
    try:
        return json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def describe_result(summary: dict, output_dir: Path, markdown: bool = False) -> list[str]:
    """Describe a finished run, leading with anything that makes it incomplete.

    The lines are plain text for the command line, or Markdown for the page.
    """
    lines = []
    if summary["stopped_early"]:
        lines.append(f"This run did not finish. {summary['stop_reason']}")
    if summary["failed_chunks"]:
        lines.append(f"{summary['failed_chunks']} chunks could not be checked. See the report.")
    relevant = summary["status_counts"].get("relevant", 0)
    cost_note = f" {COST_NOTE}" if summary["cost_may_be_understated"] else ""
    lines.extend(
        [
            f"{relevant} of {summary['paper_count']} papers have relevant evidence.",
            f"Actual cost: {format_cost(summary['cost_usd'])}.{cost_note}",
            f"Runtime: {format_runtime(summary['runtime_seconds'])}",
            f"Report: {format_path(output_dir / 'report.md', markdown)}",
        ]
    )
    return lines


def describe_crash(output_dir: Path, markdown: bool = False) -> str:
    """Describe a run that ended without a summary, as plain text or as Markdown for the page."""
    finished = count_finished_papers(output_dir)
    folder = format_path(output_dir, markdown)
    return f"The exhaustive search stopped unexpectedly. {finished} papers were saved in {folder}. See run.log there."
