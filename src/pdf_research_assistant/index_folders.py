"""Which PDF folder a library's indexes are named after, so an index is kept when its PDF folder moves (#203).

PaperQA names each index after the PDF folder's full path and the index settings (Settings.get_index_name), but an
index lists its PDFs by their paths inside that folder, so what it holds stays right when the folder moves. So the
app keeps naming a library's indexes after the folder they were first built from, and gives PaperQA that name in
`agent.index.name`. Every index of that folder, one for each set of index settings, is then found as before, and no
index file is renamed, moved or copied.

`index_folders.json`, beside the index folders, holds the folder to name indexes after for each PDF folder the
library has used. A folder that is not in it yet is settled once, by find_folder:

- a folder the last built index was read from, or that has an index of its own, keeps its own indexes;
- a folder holding more than half of the PDFs in an index of an earlier folder, at the same paths, is that folder
  moved, and keeps using its indexes;
- any other folder is a different set of PDFs and gets an index of its own, so the old one is left alone. That is
  not written down until the index is built, so a synced folder that is still filling up is looked at again.

More than half, because a rebuild removes the PDFs that are no longer in the folder: what that loses is always less
than starting again would cost, and one deleted PDF doesn't cost a whole index.

This module must stay free of PaperQA imports.
"""

import contextlib
import json
import os
import pickle
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath

FOLDERS_FILE = "index_folders.json"
# PaperQA's mark in an index's file list for a PDF that failed to index.
FAILED = "ERROR"


def full_path(folder: object) -> str:
    """Return the folder's full path as PaperQA writes it into an index's name.

    A full path from another kind of computer is kept as it is.
    """
    if PureWindowsPath(str(folder)).is_absolute() or PurePosixPath(str(folder)).is_absolute():
        return str(folder)
    return str(Path(str(folder)).absolute())


def load(index_root: Path) -> dict[str, str]:
    """Return the folder to name indexes after for each PDF folder, skipping anything unusable."""
    try:
        saved = json.loads((Path(index_root) / FOLDERS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(saved, dict):
        return {}
    return {folder: named for folder, named in saved.items() if isinstance(named, str) and named}


def remember(index_root: Path, folder: str, named_after: str) -> None:
    """Keep which folder this PDF folder's indexes are named after. Gives up quietly when it cannot be written,
    since the same answer is worked out again next time."""
    path = Path(index_root) / FOLDERS_FILE
    partial = path.with_name(f"{FOLDERS_FILE}.{os.getpid()}.tmp")
    text = json.dumps(load(index_root) | {folder: named_after}, indent=2, ensure_ascii=False) + "\n"
    try:
        # Written whole and then moved into place, so another process never reads a half-written file.
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def index_name(settings: object, folder: str) -> str:
    """Return PaperQA's name for the index with these settings, named after this folder instead of the PDF folder."""
    if folder == full_path(settings.agent.index.paper_directory):
        return settings.get_index_name()
    # A string is hashed as it is, so a path from another drive or computer gives the name it gave there.
    index = settings.agent.index.model_copy(update={"paper_directory": folder})
    agent = settings.agent.model_copy(update={"index": index})
    return settings.model_copy(update={"agent": agent}).get_index_name()


def active_name(settings: object) -> str:
    """Return the name of the index PaperQA uses with these settings, chosen the way PaperQA chooses it."""
    return settings.agent.index.name or settings.get_index_name()


def indexed_files(index_dir: Path) -> list[str]:
    """Return the PDFs an index holds, as PaperQA lists them, without the ones that failed; empty without an index."""
    try:
        entries = pickle.loads(zlib.decompress((Path(index_dir) / "files.zip").read_bytes()))
        return [file for file, status in entries.items() if status != FAILED]
    except Exception:
        return []


def share_in_folder(files: list[str], paper_dir: Path) -> float:
    """Return how much of an index's PDFs are in the folder at the same paths, or 0 unless it is more than half.

    It looks for each PDF by its path rather than listing the folder, and stops once half of them are missing. A
    path written another way than this computer writes it counts as missing, because PaperQA would not match it.
    """
    missing = 0
    for file in files:
        path = Path(file)
        if path.is_absolute() or str(path) != file or not os.path.isfile(Path(paper_dir) / path):
            missing += 1
            if missing * 2 >= len(files):
                return 0
    return (len(files) - missing) / len(files) if files else 0


def recorded_folder(record: dict | None) -> tuple[str | None, str | None]:
    """Return the PDF folder the last built index was read from and the folder it is named after, from
    index_record's record; None for both when it does not say."""
    folder = ((record or {}).get("values") or {}).get("paper_directory")
    if not isinstance(folder, str) or not folder:
        return None, None
    named_after = record.get("named_after")
    return full_path(folder), named_after if isinstance(named_after, str) and named_after else full_path(folder)


def find_moved_from(settings: object, index_root: Path, kept: dict[str, str], record: dict | None) -> str | None:
    """Return the folder whose indexes this PDF folder should go on using, because its PDFs came from there; None
    when there is none. The folder with the largest share of its PDFs here wins, the last built one if equal."""
    paper_dir = Path(settings.agent.index.paper_directory)
    _folder, last = recorded_folder(record)
    best, best_share = None, 0
    if not paper_dir.is_dir():
        return None
    for named_after in dict.fromkeys(([last] if last else []) + list(kept.values())):
        files = indexed_files(index_root / index_name(settings, named_after))
        if not files and named_after == last:
            # The index settings changed as well, so there is no index with these ones to compare.
            files = indexed_files(index_root / record["index"])
        share = share_in_folder(files, paper_dir)
        if share > best_share:
            best, best_share = named_after, share
    return best


def find_folder(settings: object, record: dict | None) -> str:
    """Return the folder to name this library's indexes after, and keep the answer once it is settled.

    record is what index_record.load returns: the last built index, with the PDF folder it was read from.
    """
    index_root = Path(settings.agent.index.index_directory)
    folder = full_path(settings.agent.index.paper_directory)
    kept = load(index_root)
    if folder in kept:
        return kept[folder]
    last_folder, last_named_after = recorded_folder(record)
    if folder == last_folder:
        named_after = last_named_after
    elif indexed_files(index_root / settings.get_index_name()):
        named_after = folder
    else:
        named_after = find_moved_from(settings, index_root, kept, record)
    if named_after is None:
        return folder
    remember(index_root, folder, named_after)
    return named_after
