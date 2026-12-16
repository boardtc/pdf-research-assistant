"""Libraries: a name, a PDF folder and an optional paper list, each with its own index folder (#198).

The libraries and the one in use are kept in libraries.json in the project folder, which Git ignores. Until the
file exists there is one library, the setup in `.env` (`PAPER_DIR`, `MANIFEST_PATH`, `INDEX_DIR`), which keeps
using the index already under `INDEX_DIR`. Every other library keeps its index in `INDEX_DIR/libraries/<name>/`,
so building one library never adds PDFs to or removes them from another's index.

The query, rebuild and exhaustive processes read the library in use from the file when they start, so the app
writes it before restarting them. `pdf-research --library` names its library in `PDF_RESEARCH_LIBRARY` instead,
which those processes read first. This module must stay free of PaperQA imports.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The tests point this somewhere else, so a developer's own libraries never leak in.
LIBRARIES_ENV = "PDF_RESEARCH_LIBRARIES_FILE"
LIBRARIES_PATH = Path(os.getenv(LIBRARIES_ENV) or PROJECT_ROOT / "libraries.json")
# `pdf-research --library` sets this for the processes it starts, so they use that library without changing the
# one saved for the app (#199).
CHOSEN_ENV = "PDF_RESEARCH_LIBRARY"
LIBRARIES_FOLDER = "libraries"
# Characters Windows does not allow in a folder name, since each library's name is its index folder's name.
NOT_ALLOWED = set('<>:"/\\|?*')
MAX_LENGTH = 60


@dataclass(frozen=True)
class Library:
    name: str
    paper_dir: Path
    paper_list: Path | None
    index_dir: Path


def first_library(paper_dir: Path, manifest_path: Path | None, index_dir: Path) -> Library:
    """The setup in `.env` as a library, named after its PDF folder, using the index already under `INDEX_DIR`."""
    return Library(Path(paper_dir).name or "Library", Path(paper_dir), manifest_path, Path(index_dir))


def from_env() -> Library:
    """The first library, read from `.env` the way bootstrap reads it, for the command line, which names its library
    before loading PaperQA."""
    from dotenv import load_dotenv

    # Only the project's own .env, as in bootstrap (#186).
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("PAPER_DIR"):
        raise RuntimeError("PAPER_DIR is not set. Configure it in .env or your environment before running the app.")
    return first_library(
        Path(os.environ["PAPER_DIR"]).expanduser(),
        Path(os.getenv("MANIFEST_PATH") or PROJECT_ROOT / "manifest.csv").expanduser(),
        Path(os.getenv("INDEX_DIR") or PROJECT_ROOT / "index").expanduser(),
    )


def _to_json(library: Library) -> dict:
    return {
        "name": library.name,
        "paper_dir": str(library.paper_dir),
        "paper_list": str(library.paper_list) if library.paper_list else None,
        "index_dir": str(library.index_dir),
    }


def _from_json(entry: dict) -> Library:
    return Library(
        entry["name"],
        Path(entry["paper_dir"]),
        Path(entry["paper_list"]) if entry.get("paper_list") else None,
        Path(entry["index_dir"]),
    )


def load(first: Library, path: Path | None = None) -> tuple[list[Library], str]:
    """Return the libraries and the name of the one in use; just `first` while no usable file is kept."""
    try:
        saved = json.loads((path or LIBRARIES_PATH).read_text(encoding="utf-8"))
        libraries = [_from_json(entry) for entry in saved["libraries"]]
    except (OSError, ValueError, KeyError, TypeError):
        return [first], first.name
    if not libraries:
        return [first], first.name
    names = [library.name for library in libraries]
    return libraries, saved.get("active") if saved.get("active") in names else names[0]


def _save(libraries: list[Library], active: str, path: Path | None) -> None:
    data = {"active": active, "libraries": [_to_json(library) for library in libraries]}
    (path or LIBRARIES_PATH).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def active(first: Library, path: Path | None = None) -> Library:
    """Return the library in use: the one the command line named, if it did, or else the one saved for the app."""
    if os.getenv(CHOSEN_ENV):
        return find(os.environ[CHOSEN_ENV], first, path)
    libraries, name = load(first, path)
    return next(library for library in libraries if library.name == name)


def describe(first: Library, path: Path | None = None) -> list[str]:
    """List the libraries for the command line, marking the one last chosen in the app."""
    libraries, name = load(first, path)
    return ["Libraries:"] + [
        f"- {library.name}" + (" (last chosen in the app)" if library.name == name else "") for library in libraries
    ]


def find(name: str, first: Library, path: Path | None = None) -> Library:
    """Return the library with this name, ignoring capitals; raise ValueError when there is none."""
    libraries, _active = load(first, path)
    for library in libraries:
        if library.name.casefold() == name.strip().casefold():
            return library
    raise ValueError(f"There is no library called “{name.strip()}”.")


def check_name(name: str, libraries: list[Library]) -> str:
    """Return the name trimmed, or raise ValueError when it can't be a library's name."""
    name = name.strip()
    if not name:
        raise ValueError("Give the library a name.")
    if len(name) > MAX_LENGTH:
        raise ValueError(f"Use at most {MAX_LENGTH} characters for a library name.")
    if NOT_ALLOWED & set(name) or name.endswith(".") or name in {".", ".."}:
        raise ValueError('A library name can\'t contain < > : " / \\ | ? * or end with a dot.')
    if any(library.name.casefold() == name.casefold() for library in libraries):
        raise ValueError(f"There is already a library called “{name}”.")
    return name


def add(name: str, paper_dir: str, paper_list: str, first: Library, index_root: Path, path: Path | None = None) -> Library:
    """Add a library and make it the one in use; raise ValueError for a bad name, folder or paper list.

    Its index folder is `index_root/libraries/<name>/`, which stays empty until the index is rebuilt, or the first
    library's when that one was removed and its PDF folder is added back.
    """
    libraries, _active = load(first, path)
    name = check_name(name, libraries)
    folder = Path(paper_dir.strip().strip('"')).expanduser()
    if not paper_dir.strip() or not folder.is_dir():
        raise ValueError(f"The PDF folder “{paper_dir.strip()}” doesn't exist.")
    listed = Path(paper_list.strip().strip('"')).expanduser() if paper_list.strip() else None
    if listed and not listed.is_file():
        raise ValueError(f"The paper list “{paper_list.strip()}” doesn't exist.")
    index_dir = Path(index_root) / LIBRARIES_FOLDER / name
    # The .env setup added back after being removed uses its index in INDEX_DIR again.
    if first not in libraries and folder.resolve() == first.paper_dir.resolve():
        index_dir = first.index_dir
    library = Library(name, folder, listed, index_dir)
    _save([*libraries, library], name, path)
    return library


def remove(name: str, first: Library, path: Path | None = None) -> Library:
    """Take a library off the list and return the one in use afterwards. No PDF or index file is deleted.

    Raises ValueError for the last library, or a name that isn't on the list.
    """
    libraries, current = load(first, path)
    if len(libraries) == 1:
        raise ValueError("The last library can't be removed.")
    library = find(name, first, path)
    left = [other for other in libraries if other.name != library.name]
    current = left[0].name if current == library.name else current
    _save(left, current, path)
    return next(other for other in left if other.name == current)


def switch(name: str, first: Library, path: Path | None = None) -> Library:
    """Make the named library the one in use, and return it."""
    libraries, _active = load(first, path)
    library = find(name, first, path)
    _save(libraries, library.name, path)
    return library
