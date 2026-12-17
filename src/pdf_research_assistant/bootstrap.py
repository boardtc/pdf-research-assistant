"""Shared startup and runtime wiring for the UI, CLI, and rebuild scripts.

Edit .env or environment variables for local configuration; this module is
internal project wiring.
"""

import csv
from copy import deepcopy
from functools import partial
import os
import pickle
import zlib
from pathlib import Path
from pathlib import PurePosixPath
from urllib.parse import urlparse

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
# Only the project's own .env: with no path, python-dotenv searches the folders above too, and from a worktree finds
# the main checkout's (#186). Loaded before PaperQA, so LiteLLM's own variables work from .env as well.
load_dotenv(PROJECT_ROOT / ".env")

from paperqa import Settings
from paperqa.settings import AgentSettings, AnswerSettings, IndexSettings, ParsingSettings

from pdf_research_assistant import (
    index_folders,
    index_record,
    libraries,
    local_llm,
    paper_list,
    rate_profiles,
    saved_answers,
    saved_settings,
    scope_change,
    settings_groups,
)
from pdf_research_assistant.pdf_parser import parse_pdf_with_fallback

# Avoid reusing opened Tantivy indexes across different asyncio event loops.
os.environ.setdefault("PQA_INDEX_DONT_CACHE_INDEXES", "true")

PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
LOOPBACK_PROXY_HOSTS = {"127.0.0.1", "localhost", "::1"}

DEFAULT_INDEX_DIR = PROJECT_ROOT / "index"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "manifest.csv"
FAILED_DOCUMENT_ADD_ID = "ERROR"
MODEL_NAME = "gpt-4o-mini"
PDF_EXTENSIONS = {".pdf"}
# How sharply images and tables are drawn when they are read from PDFs. PaperQA's reader draws them at 72
# dots per inch, where the text in a table is barely readable. PaperQA does not name an index after this,
# so changing it keeps the index in use and only affects PDFs read afterwards.
PICTURE_DPI = 150


def sanitize_proxy_environment() -> None:
    """Drop obviously broken loopback proxy placeholders from the process environment."""
    for name in PROXY_ENV_VARS:
        value = os.getenv(name)
        if not value:
            continue
        parsed = urlparse(value)
        if parsed.hostname in LOOPBACK_PROXY_HOSTS and parsed.port == 9:
            os.environ.pop(name, None)


sanitize_proxy_environment()


def env_path(name: str, default: Path | None = None, required: bool = False) -> Path:
    value = os.getenv(name)
    if value:
        return Path(value).expanduser()
    if default is not None:
        return default
    if required:
        raise RuntimeError(
            f"{name} is not set. Configure it in .env or your environment before running the app."
        )
    raise RuntimeError(f"{name} is not set.")


ENV_PAPER_DIR = env_path("PAPER_DIR", required=True)
ENV_INDEX_DIR = env_path("INDEX_DIR", DEFAULT_INDEX_DIR)
ENV_MANIFEST_PATH = env_path("MANIFEST_PATH", DEFAULT_MANIFEST_PATH)
# The setup in .env is the first library and keeps the index already under INDEX_DIR (#198).
FIRST_LIBRARY = libraries.first_library(ENV_PAPER_DIR, ENV_MANIFEST_PATH, ENV_INDEX_DIR)


def use_library(library: libraries.Library) -> None:
    """Point the PDF folder, paper list and index folder every lookup here uses at this library.

    MANIFEST_PATH is None for a library without a paper list. Other processes take up the library in use from
    libraries.json when they import this module.
    """
    global LIBRARY, PAPER_DIR, INDEX_DIR, MANIFEST_PATH
    LIBRARY = library
    PAPER_DIR, INDEX_DIR, MANIFEST_PATH = library.paper_dir, library.index_dir, library.paper_list


def reload_library() -> libraries.Library:
    """Use the library saved as in use, which another process or browser tab may have switched, and return it."""
    use_library(libraries.active(FIRST_LIBRARY))
    return LIBRARY


reload_library()


def manifest_exists(manifest_path: Path | None = None) -> bool:
    """Return whether a manifest file is present at the given path, or the library's; never when it has none."""
    manifest_path = manifest_path or MANIFEST_PATH
    return manifest_path is not None and manifest_path.exists()


def normalize_relative_pdf_path(file_location: str | Path) -> str:
    """Normalize a relative PDF path to a forward-slash form for stable comparisons."""
    value = str(file_location).replace("\\", "/").strip()
    return str(PurePosixPath(value))


def load_allowed_manifest_paths(manifest_path: Path | None = None) -> set[str]:
    """Load manifest-listed PDF paths in a normalized relative form, from the library's paper list by default."""
    manifest_path = manifest_path or MANIFEST_PATH
    if not manifest_exists(manifest_path):
        return set()
    with open(manifest_path, newline="", encoding="utf-8-sig") as handle:
        return {
            normalize_relative_pdf_path(row["file_location"])
            for row in csv.DictReader(handle)
            if row.get("file_location")
        }


def saved_scope() -> tuple[str, bool]:
    """Return the saved manifest scope and whether subfolders are searched; PaperQA's own defaults when unsaved.

    Every part of the app that decides which PDFs are in scope reads these two choices, so the index, the
    counts, exhaustive search and the estimates all agree.
    """
    saved = saved_settings.load()
    return (
        saved.get("manifest_scope", settings_groups.MANIFEST_SCOPE_USE),
        saved.get("recurse_subdirectories", True),
    )


def manifest_paths_in_scope(
    manifest_scope: str, recurse: bool, manifest_path: Path | None = None
) -> set[str]:
    """Return the paper list's PDF paths that a scope allows; empty when the list is left out or has no paths."""
    return scope_change.manifest_paths_in_scope(load_allowed_manifest_paths(manifest_path), manifest_scope, recurse)


def get_allowed_paths(manifest_path: Path | None = None) -> set[str]:
    """Return the relative PDF paths the saved scope allows from the manifest; empty when no manifest is in use."""
    return manifest_paths_in_scope(*saved_scope(), manifest_path)


def use_manifest(manifest_path: Path | None = None) -> bool:
    """Return whether manifest scoping is active for the current configuration."""
    return bool(get_allowed_paths(manifest_path))


def normalize_file_location(file_location: str | Path, paper_dir: Path | None = None) -> str:
    """Convert an indexed file path into the manifest-style relative path form."""
    paper_dir = paper_dir or PAPER_DIR
    value = normalize_relative_pdf_path(file_location)
    prefix = normalize_relative_pdf_path(paper_dir).rstrip("/")
    if prefix and value.startswith(prefix + "/"):
        return value[len(prefix) + 1 :]
    return value


def only_manifest(path: str | Path, library: libraries.Library | None = None) -> bool:
    """Allow only manifest-listed PDFs, or all PDFs when no manifest is configured; the library in use by default."""
    if library is None:
        current_allowed_paths, paper_dir = get_allowed_paths(), PAPER_DIR
    else:
        listed = manifest_paths_in_scope(*saved_scope(), library.paper_list) if library.paper_list else set()
        current_allowed_paths, paper_dir = listed, library.paper_dir
    if not current_allowed_paths:
        return Path(path).suffix.lower() in PDF_EXTENSIONS
    return normalize_file_location(path, paper_dir=paper_dir) in current_allowed_paths


def iter_index_file_archives(index_dir: Path) -> list[Path]:
    """Return the relevant index archive files for either a shard dir or an index root dir.

    The index of past answers beside the shards lists answers, not PDFs, so it is left out.
    """
    direct_archive = index_dir / "files.zip"
    if direct_archive.exists():
        return [direct_archive]
    return [path for path in index_dir.glob("*/files.zip") if path.parent.name != saved_answers.INDEX_NAME]


def files_without_text(index_dir: Path, files: dict[str, str]) -> set[str]:
    """Return the PDFs in an index's file list whose stored text is missing from the index, without the failed ones,
    which never had any. A question cannot read such a PDF, though PaperQA lists it as indexed (#231)."""
    stored = {path.name for path in (index_dir / "docs").glob("*.zip")}
    return {
        file_location
        for file_location, status in files.items()
        if status != FAILED_DOCUMENT_ADD_ID and f"{status}.zip" not in stored
    }


def read_file_list(file_index: Path) -> dict[str, str]:
    """Return an index's file list, with the PDFs that failed to index but without those whose stored text is missing,
    as a rebuild indexes them again. Empty when the list cannot be read."""
    try:
        files = pickle.loads(zlib.decompress(file_index.read_bytes()))
    except Exception:
        return {}
    lost = files_without_text(file_index.parent, files)
    return {file_location: status for file_location, status in files.items() if file_location not in lost}


def get_active_index_dir(settings: Settings | None = None) -> Path:
    """Return the folder of the index PaperQA uses with these settings."""
    current_settings = settings or build_settings()
    return Path(current_settings.agent.index.index_directory) / index_folders.active_name(current_settings)


def get_indexed_doc_count(index_dir: Path | None = None) -> int:
    """Count indexed PDFs that are in scope for the current manifest settings."""
    index_dir = index_dir or INDEX_DIR
    if not index_dir.exists():
        return 0
    current_allowed_paths = get_allowed_paths()
    current_use_manifest = bool(current_allowed_paths)
    _manifest_scope, recurse = saved_scope()
    indexed = set()
    for file_index in iter_index_file_archives(index_dir):
        for file_location, status in read_file_list(file_index).items():
            if status == FAILED_DOCUMENT_ADD_ID:
                continue
            normalized = normalize_file_location(file_location)
            # Entries in subfolders stay in the index until a rebuild once subfolders are no longer searched;
            # the page counts only the PDFs in scope and warns about the others (get_out_of_scope_files).
            if not recurse and "/" in normalized:
                continue
            if not current_use_manifest or normalized in current_allowed_paths:
                indexed.add(normalized)
    return len(indexed)


def get_index_entries(index_dir: Path) -> set[str]:
    """Return every PDF the index lists in the manifest form, failed ones included, whatever the scope.

    A PDF whose stored text is missing is left out (read_file_list).
    """
    entries = set()
    if not index_dir.exists():
        return entries
    for file_index in iter_index_file_archives(index_dir):
        entries.update(normalize_file_location(file_location) for file_location in read_file_list(file_index))
    return entries


def count_when_every_pdf_failed(index_dir: Path) -> int:
    """Return how many PDFs the index lists when every one of them failed to index, or 0 otherwise.

    PaperQA lists failed PDFs too, so it does not see such an index as empty, though there is nothing to search.
    """
    entries = get_index_entries(index_dir)
    failed = {normalize_file_location(file_location) for file_location in get_failed_files(index_dir)}
    return len(entries) if entries == failed else 0


def get_files_in_scope(paper_dir: Path) -> set[str]:
    """Return the PDFs PaperQA would index on a rebuild, as paths under the PDF folder.

    That is everything in the folder, and its subfolders when they are searched, that only_manifest lets
    through. The folder must exist.
    """
    # Read once here, where only_manifest would read the manifest again for every file.
    allowed_paths = get_allowed_paths()
    _manifest_scope, recurse = saved_scope()
    in_scope = set()
    for path in paper_dir.rglob("*") if recurse else paper_dir.iterdir():
        relative = normalize_relative_pdf_path(path.relative_to(paper_dir))
        if relative in allowed_paths if allowed_paths else path.suffix.lower() in PDF_EXTENSIONS:
            in_scope.add(relative)
    return in_scope


def get_missing_listed_files(files_in_scope: set[str]) -> list[str]:
    """Return the paper list's PDFs in scope that are not in the PDF folder, given what get_files_in_scope found."""
    return sorted(get_allowed_paths() - files_in_scope)


def get_unindexed_files(
    index_dir: Path, paper_dir: Path | None = None, files_in_scope: set[str] | None = None
) -> list[str]:
    """Return the PDFs in the PDF folder that the index does not list yet, as paths under the folder.

    These are the files PaperQA would index on a rebuild. A PDF that failed to index is listed in the index
    already, so it is not counted here. files_in_scope saves reading the folder again when it was just read.
    """
    paper_dir = paper_dir or PAPER_DIR
    if not paper_dir.exists():
        return []
    if files_in_scope is None:
        files_in_scope = get_files_in_scope(paper_dir)
    return sorted(files_in_scope - get_index_entries(index_dir))


def get_files_to_index(
    index_dir: Path, paper_dir: Path | None = None, files_in_scope: set[str] | None = None
) -> list[str]:
    """Return the PDFs a rebuild will index, as paths under the PDF folder: the ones the index does not list yet,
    and the ones that failed before and are still in scope, which the rebuild tries again. files_in_scope is as in
    get_unindexed_files.
    """
    paper_dir = paper_dir or PAPER_DIR
    if not paper_dir.exists():
        return []
    in_scope = get_files_in_scope(paper_dir) if files_in_scope is None else files_in_scope
    failed = {normalize_file_location(file, paper_dir=paper_dir) for file in get_failed_files(index_dir)}
    return sorted((in_scope - get_index_entries(index_dir)) | (failed & in_scope))


def get_out_of_scope_files(
    index_dir: Path, paper_dir: Path | None = None, files_in_scope: set[str] | None = None
) -> list[str]:
    """Return the PDFs the index holds that are no longer in scope, as paths under the PDF folder.

    Questions search the index as it is and never sync it with the folder, so these are still searched until a
    rebuild removes them: PDFs left out by a narrower paper list or with subfolders turned off, and PDFs
    deleted from the folder. A PDF that failed to index is never searched, so it is not counted here. Nothing
    is counted while the PDF folder is missing. files_in_scope is as in get_unindexed_files.
    """
    paper_dir = paper_dir or PAPER_DIR
    if not paper_dir.exists():
        return []
    indexed = set()
    for file_index in iter_index_file_archives(index_dir) if index_dir.exists() else []:
        indexed.update(
            normalize_file_location(file_location, paper_dir=paper_dir)
            for file_location, status in read_file_list(file_index).items()
            if status != FAILED_DOCUMENT_ADD_ID
        )
    if not indexed:
        return []
    if files_in_scope is None:
        files_in_scope = get_files_in_scope(paper_dir)
    return sorted(indexed - files_in_scope)


def get_failed_files(index_dir: Path | None = None) -> list[str]:
    """Return unique file paths that PaperQA recorded as failed during indexing."""
    index_dir = index_dir or INDEX_DIR
    failed = []
    if not index_dir.exists():
        return failed
    for file_index in iter_index_file_archives(index_dir):
        try:
            data = pickle.loads(zlib.decompress(file_index.read_bytes()))
        except Exception:
            continue
        for file_location, status in data.items():
            if status == FAILED_DOCUMENT_ADD_ID:
                failed.append(str(file_location))
    return sorted(set(failed))


def get_model_settings() -> tuple[str, dict]:
    """Return the model name and config for answers: a saved local LLM, or else the hosted model.

    The rate limits are added later by build_settings, from the chosen rate profile.
    """
    saved_local_llm = local_llm.load_config()
    if saved_local_llm:
        return local_llm.litellm_model(saved_local_llm)
    return MODEL_NAME, {}


def build_settings(library: libraries.Library | None = None) -> Settings:
    """Build the shared PaperQA settings object used across all entry points, with the sidebar choices applied.

    It is for the library in use unless another is given: its PDF folder, paper list and index folder.
    """
    if library is None:
        paper_dir, index_dir, files_filter = PAPER_DIR, INDEX_DIR, only_manifest
        manifest_file = MANIFEST_PATH if manifest_exists() else None
    else:
        paper_dir, index_dir = library.paper_dir, library.index_dir
        files_filter = partial(only_manifest, library=library)
        manifest_file = library.paper_list if library.paper_list and library.paper_list.exists() else None
    model_name, model_config = get_model_settings()
    settings = Settings(
        llm=model_name,
        summary_llm=model_name,
        llm_config=deepcopy(model_config),
        summary_llm_config=deepcopy(model_config),
        answer=AnswerSettings(),
        parsing=ParsingSettings(
            multimodal=False,
            use_doc_details=False,
            parse_pdf=parse_pdf_with_fallback,
            # PaperQA's own chunk size and overlap, plus sharper pictures.
            reader_config={"chunk_chars": 5000, "overlap": 250, "dpi": PICTURE_DPI},
        ),
        agent=AgentSettings(
            agent_llm=model_name,
            agent_llm_config=deepcopy(model_config),
            index=IndexSettings(
                paper_directory=paper_dir,
                index_directory=index_dir,
                manifest_file=manifest_file,
                use_absolute_paper_directory=False,
                recurse_subdirectories=True,
                concurrency=1,
                files_filter=files_filter,
            ),
        ),
    )
    # PaperQA's own reader finds no paper list row for a PDF in a subfolder on Windows (#160).
    paper_list.use_with_paperqa()
    # A rate profile saved in the sidebar replaces this one when saved_settings.apply runs.
    rate_profiles.apply_profile(settings, rate_profiles.DEFAULT_PROFILE)
    saved_settings.apply(settings)
    local_llm.fit_context(settings)
    # Last, because the name follows the index settings too. PaperQA's own name would change with the PDF folder.
    folder = index_folders.find_folder(settings, index_record.load_from(index_dir))
    settings.agent.index.name = index_folders.index_name(settings, folder)
    return settings

