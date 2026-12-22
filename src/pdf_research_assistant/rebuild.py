import argparse
import asyncio
import contextlib
import contextvars
import importlib
import inspect
import json
import os
import pickle
import sys
import zlib
from pathlib import Path

# Before LiteLLM: the package has it use its own copy of its price list, which it otherwise fetches on import and
# for every PDF (#260, #263).
import pdf_research_assistant  # noqa: F401

import litellm
from lmi.cost_tracker import GLOBAL_COST_TRACKER, enable_cost_tracking
from paperqa.agents.search import get_directory_index
from paperqa.docs import Docs
from paperqa.settings import Settings
from tantivy import Document, Query
from tenacity import stop_after_attempt

from pdf_research_assistant import (
    identical_pdfs,
    index_folders,
    index_record,
    libraries,
    local_llm,
    openai_use,
    rebuild_client,
    rebuild_estimate,
)
from pdf_research_assistant.bootstrap import (
    FAILED_DOCUMENT_ADD_ID,
    FIRST_LIBRARY,
    LIBRARY,
    PAPER_DIR,
    build_settings,
    files_without_text,
    get_allowed_paths,
    get_failed_files,
    get_files_in_scope,
    get_files_to_index,
    get_index_entries,
    get_indexed_doc_count,
    get_missing_listed_files,
    get_out_of_scope_files,
    normalize_file_location,
    saved_scope,
    use_library,
)
from pdf_research_assistant.saved_answers import LOCK_ATTEMPTS, release_writer

settings = build_settings()

# How many PDFs the index does not hold were left unstarted because the app asked this rebuild to stop.
stop_state = {"skipped": 0}


def new_run_state() -> dict:
    """Return what a rebuild keeps track of as it runs. PDFs are paths under the PDF folder."""
    return {
        # Whether PaperQA's build of the index ended with an error before every PDF was done.
        "failed": False,
        # The PDFs PaperQA began reading.
        "started": [],
        # The PDFs in scope when this rebuild last checked the folder, and those PaperQA found when it listed it.
        "checked": set(),
        "listed": set(),
        # Whether the two have been compared, which is done once, when PaperQA has listed the folder.
        "compared": False,
        # The PDFs that had disappeared by the time the rebuild came to them (#214).
        "skipped": [],
        # The message naming the PDF folder, once it was found to have disappeared during the build.
        "folder_gone": None,
        # The exit code when the PDF folder or PDFs in it disappeared and that ended the rebuild.
        "exit_code": None,
    }


run_state = new_run_state()
# On Windows tantivy now and then fails to create one of the index's new files with "Access is denied" (#157).
# A failed write is tried this many times in all, each time with a new writer and a slightly longer pause.
WRITE_ATTEMPTS = 5
WRITE_RETRY_PAUSE_SECONDS = 0.5
# tantivy's words for a file it could not write, for a writer that stopped after one of its threads did, and for a
# file that a commit which failed part way left behind (#238).
WRITE_ERROR_MARKERS = (
    "IoError", "IO error", "writer was killed", "worker thread encountered an error", "FileAlreadyExists",
)
# Set while PaperQA describes a PDF's images and tables, so their calls' cost is counted as enrichment.
enriching = contextvars.ContextVar("enriching", default=False)
# The PDF PaperQA is reading, as a path under the PDF folder, so a call answered while it is read is put down to it.
reading_pdf = contextvars.ContextVar("reading_pdf", default=None)
ESTIMATE_HEADING = "Rough estimate before starting:"
# PDFs named before it says how many more there are.
REMOVED_NAMES_SHOWN = 5
NOTHING_CHANGED_NOTE = "Nothing was indexed, and nothing was removed from the index."
# How a rebuild ends when the PDF folder or PDFs in it disappear before PaperQA changes the index.
NOTHING_BUILT_EXIT_CODES = (rebuild_client.NO_FOLDER_EXIT_CODE, rebuild_client.PDFS_GONE_EXIT_CODE)
ESTIMATE_AGAIN_FAILED = "The estimate for the PDFs this rebuild started could not be worked out:"


class _StopRequested(BaseException):
    """Raised when PaperQA is about to read a PDF after a stop was asked for. Not an Exception, as with _PdfGone."""


class _FolderGone(Exception):
    """Raised inside a PDF's turn when the PDF folder had disappeared before it started."""


class _PdfGone(BaseException):
    """Raised while a PDF is read when it has disappeared.

    PaperQA's process_file records a PDF as failed for any Exception, and raises most of them again, which cancels
    every PDF still waiting. This is not an Exception, so it passes through to stop_between_pdfs, which drops it.
    """


class _RemovalStopped(Exception):
    """Raised before PaperQA removes anything from the index, when PDFs disappeared since the last check."""


def stop_requested() -> bool:
    """Say whether the app has asked this rebuild to stop, by creating the stop file it named."""
    stop_file = os.environ.get(rebuild_client.STOP_ENV)
    return bool(stop_file) and Path(stop_file).exists()


def note_skipped(pdf: str) -> None:
    """Remember a PDF that has disappeared, and name it in the file the app asked for, when it did.

    That file only tells the page, so one that cannot be written does not end the rebuild.
    """
    if pdf in run_state["skipped"]:
        return
    run_state["skipped"].append(pdf)
    skipped_file = os.environ.get(rebuild_client.SKIPPED_ENV)
    if skipped_file:
        names = json.dumps(run_state["skipped"])
        with contextlib.suppress(OSError):
            rebuild_estimate.while_locked(lambda: Path(skipped_file).write_text(names, encoding="utf-8"))


def note_gone(pdfs: list[str]) -> None:
    """Note PDFs that have disappeared: each by name, unless the whole PDF folder has disappeared with them."""
    if run_state["folder_gone"] is None:
        run_state["folder_gone"] = rebuild_client.describe_missing_folder(PAPER_DIR)
    if run_state["folder_gone"] is None:
        for pdf in pdfs:
            note_skipped(pdf)


def pdf_is_gone(path) -> bool:
    """Say whether a PDF is no longer there. Asked only once reading it has failed, so no other PDF is held up."""
    return not os.path.exists(path)


def note_listed(files_filter):
    """Wrap the filter PaperQA passes each file through as it lists the PDF folder, to keep what it found.

    This is how the rebuild knows what PaperQA found without listing the folder again.
    """

    def allow_and_note(path):
        allowed = files_filter(path)
        if allowed:
            run_state["listed"].add(pdf_under_folder(path))
        return allowed

    return allow_and_note


def compare_listing() -> None:
    """Note the PDFs that disappeared between the last check of the folder and PaperQA listing it, once."""
    if run_state["compared"]:
        return
    run_state["compared"] = True
    gone = run_state["checked"] - run_state["listed"]
    if gone:
        note_gone(sorted(gone))


def check_before_removing(index_files: dict[str, str]) -> None:
    """Raise _RemovalStopped when PaperQA is about to remove PDFs from the index that the last check still saw.
    index_files is PaperQA's file list for the index.

    It also raises when PaperQA found none of the PDFs the last check saw, whatever the index holds, as the folder
    is then as good as missing. PDFs that were already missing at the last check are removed as usual.
    """
    gone = run_state["checked"] - run_state["listed"]
    if not gone:
        return
    if run_state["listed"] and not gone & {normalize_file_location(file) for file in index_files}:
        return
    compare_listing()
    if run_state["folder_gone"] is None:
        run_state["exit_code"] = rebuild_client.PDFS_GONE_EXIT_CODE
    raise _RemovalStopped


class _FolderCheckingSemaphore:
    """Stands in for PaperQA's concurrency limit, and turns a PDF away once the PDF folder has disappeared.

    PaperQA queues every PDF at once and each takes its turn at this limit, so the turn is the moment a PDF
    starts. A stop is checked for later, in mark_started, once PaperQA knows whether the index holds the PDF (#225).
    """

    def __init__(self, inner):
        self._inner = inner

    async def __aenter__(self):
        await self._inner.__aenter__()
        if run_state["folder_gone"]:
            await self._inner.__aexit__(None, None, None)
            raise _FolderGone
        return self

    async def __aexit__(self, *exc_info):
        return await self._inner.__aexit__(*exc_info)


def stop_between_pdfs(process_file):
    """Wrap PaperQA's per-PDF step so that no new PDF starts after a stop was asked for or the PDF folder
    disappeared, and so that a PDF that has disappeared is skipped without ending the build.

    Nothing is cancelled or killed: PDFs under way finish, and PaperQA's own closing save of the index runs. A PDF
    the index already holds has nothing to start, so a stop does not turn it away or count it (#225).
    """
    signature = inspect.signature(process_file)

    async def stoppable_process_file(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.arguments["semaphore"] = _FolderCheckingSemaphore(bound.arguments["semaphore"])
        # PaperQA has listed the folder by the time it passes the first PDF here.
        compare_listing()
        try:
            return await process_file(*bound.args, **bound.kwargs)
        except _StopRequested:
            stop_state["skipped"] += 1
        except (_FolderGone, _PdfGone):
            # Already noted in run_state. The PDF is neither indexed nor recorded as failed.
            return None

    return stoppable_process_file


def pdf_under_folder(path) -> str:
    """Return a PDF's path under the PDF folder, as the list of PDFs to index gives it, or as given when it is
    somewhere else."""
    try:
        return Path(path).absolute().relative_to(Path(PAPER_DIR).absolute()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def note_started(pdf: str) -> None:
    if pdf not in run_state["started"]:
        run_state["started"].append(pdf)


def mark_started(aadd):
    """Wrap PaperQA's reading of a PDF into a Docs, so the PDFs this rebuild really started are kept in
    run_state["started"] and the estimate can be compared for those alone (#178).

    PaperQA's process_file reads only a PDF the index does not hold. A PDF counts once its reading ends, with or
    without an error of its own. When another PDF's error ends the build, PaperQA cancels the PDF it had just begun
    reading, usually while that PDF waits for its first answer: it counts only if one of its calls was answered,
    which CostCounter notes through reading_pdf.

    A PDF that has disappeared by then is noted and passed over instead (#214), and it too counts only if one of its
    calls was answered.

    Once a stop was asked for, the PDF is turned away before any of it is read.
    """
    signature = inspect.signature(aadd)

    async def aadd_and_mark(*args, **kwargs):
        if stop_requested():
            raise _StopRequested
        path = signature.bind(*args, **kwargs).arguments["path"]
        pdf = pdf_under_folder(path)
        token = reading_pdf.set(pdf)
        try:
            result = await aadd(*args, **kwargs)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            if isinstance(error, Exception) and pdf_is_gone(path):
                note_gone([pdf])
                raise _PdfGone from error
            note_started(pdf)
            raise
        finally:
            reading_pdf.reset(token)
        note_started(pdf)
        return result

    return aadd_and_mark


def is_write_error(error: BaseException) -> bool:
    """Say whether an error is tantivy failing to write one of the index's files, which a new writer can retry."""
    return isinstance(error, ValueError) and any(marker in str(error) for marker in WRITE_ERROR_MARKERS)


def commit_landed(meta_before: str | None, meta_after: str | None) -> bool:
    """Say whether a commit that failed had already written the index's record of its contents, meta.json.

    Its PDFs are then in the index, and adding them again would put them there twice. When either reading
    failed, the answer is no: twice in the index is better than not at all.
    """
    return meta_before is not None and meta_after is not None and meta_before != meta_after


def entries_to_keep(entries: list[dict], listed: dict[str, str], filehash) -> list[dict]:
    """Return the search entries of the PDFs the index lists, one for each, leaving out those that failed.

    entries are PaperQA's fields for each PDF, listed is its file list, and filehash works out the hash that the list
    gives for a PDF's text. When a PDF has several entries, the one with the listed text is kept.
    """
    kept = {}
    for entry in entries:
        file_location = entry["file_location"]
        listed_hash = listed.get(file_location, FAILED_DOCUMENT_ADD_ID)
        if listed_hash == FAILED_DOCUMENT_ADD_ID:
            continue
        if file_location not in kept or filehash(entry["body"]) == listed_hash:
            kept[file_location] = entry
    return list(kept.values())


def lock_capped_index(search_index_class):
    """Return PaperQA's index class, changed so that a rebuild cannot wait hours for the writer lock, so that a
    write that fails with "Access is denied" is tried again, so that PDFs that disappeared since the rebuild
    last checked the folder are not removed (see check_before_removing), and so that removing a PDF works (#231).

    PaperQA tries for the index folder's writer lock up to 1000 times, waiting up to a minute between tries.
    On Windows a write that fails with "Access is denied" leaves its writer holding that lock, so the next
    build in the same process waited for it for hours. The class tries LOCK_ATTEMPTS times instead, and
    remembers each index it opens in `opened`, so the rebuild can let go of their writers afterwards.

    A writer whose write failed has dropped every PDF added since the last save, although PaperQA's file list
    already counts them as indexed. So the class keeps those changes in `unsaved`, and after a failed write lets
    go of the writer, gives them to a new one, and tries the write again, WRITE_ATTEMPTS times in all. A commit
    can also fail after it was written, so they are given again only when meta.json has not changed.

    PaperQA's own removal deletes a PDF's stored text even when another PDF has the same text and so the same file,
    and leaves the PDF's search entry, because it looks for the whole path as one word in a field that is split into
    words. remove_from_index here keeps a text that is still used, and drop_leftover_entries clears the entries.
    """
    save_index = search_index_class.save_index.retry_with(stop=stop_after_attempt(LOCK_ATTEMPTS))

    class LockCappedSearchIndex(search_index_class):
        opened = []

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.opened.append(self)
            # ("clear", None) for every entry, or ("add", PaperQA's fields for a PDF), in order, since the last save.
            self.unsaved = []
            self.file_list = None

        @property
        async def index_files(self) -> dict[str, str]:
            """Return PaperQA's file list, read from disk once. PaperQA reads an empty one again each time, which
            brings the last PDF removed back, and fails while the list is being saved."""
            if self.file_list is None:
                self.file_list = await super().index_files
            return self.file_list

        async def read_meta(self) -> str | None:
            """Return the text of the index's meta.json, or None when there is none yet or it cannot be read."""
            try:
                return Path(await self.index_filename, "meta.json").read_text(encoding="utf-8")
            except OSError:
                return None

        async def write_unsaved_again(self, attempt: int, meta_before: str | None) -> None:
            """Let go of the failed writer, then give a new writer every change since the last save, unless the
            failed write was a commit that had already been written.

            A commit that failed part way can leave files marking entries as deleted. The next one gives its files
            the same names and fails on them, in this rebuild or a later one, so they are deleted first (#238).
            """
            release_writer(self)
            await asyncio.sleep(WRITE_RETRY_PAUSE_SECONDS * attempt)
            async with self.writer() as writer:
                # Deletes only files that the index's last commit does not use.
                writer.garbage_collect_files()
            if commit_landed(meta_before, await self.read_meta()):
                self.unsaved.clear()
            await self.write_unsaved()

        async def write_unsaved(self) -> None:
            """Give the writer every change since the last save."""
            async with self.writer() as writer:
                for kind, item in self.unsaved:
                    if kind == "add":
                        writer.add_document(Document.from_dict(item))
                    else:
                        # Not delete_all_documents, which misses what this writer was given and has not written.
                        writer.delete_documents_by_query(Query.all_query())

        async def try_write(self, write) -> None:
            """Run a write to the index, and try it again with a new writer when tantivy cannot write a file."""
            meta_before = await self.read_meta()
            for attempt in range(1, WRITE_ATTEMPTS + 1):
                try:
                    if attempt > 1:
                        await self.write_unsaved_again(attempt - 1, meta_before)
                    await write()
                    return
                except Exception as error:
                    if attempt == WRITE_ATTEMPTS or not is_write_error(error):
                        raise
                    print(f"Writing the index failed; trying again (try {attempt + 1} of {WRITE_ATTEMPTS}): {error}")

        async def add_document(self, index_doc, document=None, lock_acquisition_max_retries=LOCK_ATTEMPTS):
            if await self.filecheck(index_doc["file_location"], self.filehash(index_doc["body"])):
                # PaperQA adds nothing for a PDF the index already holds unchanged.
                return
            tries = min(lock_acquisition_max_retries, LOCK_ATTEMPTS)
            add = super().add_document
            await self.try_write(lambda: add(index_doc, document, lock_acquisition_max_retries=tries))
            self.unsaved.append(("add", index_doc))

        async def save_index(self):
            await self.try_write(lambda: save_index(self))
            self.unsaved.clear()

        async def remove_from_index(self, file_location):
            """Take a PDF off the file list, then delete its stored text unless another listed PDF has the same.

            The list is saved first, so a question asked meanwhile never finds a listed PDF without its text. The
            search entry stays until drop_leftover_entries, which questions pass over as the PDF is not listed.
            """
            index_files = await self.index_files
            check_before_removing(index_files)
            filehash = index_files.pop(file_location, None)
            if filehash is None:
                return
            await self.save_index()
            if filehash not in index_files.values():
                text = await self.docs_index_directory / f"{filehash}.{self.storage.extension()}"
                await text.unlink(missing_ok=True)

        async def drop_leftover_entries(self) -> None:
            """Clear the search entries of PDFs the index no longer lists, and any extra ones of those it does.

            An entry cannot be deleted by its path alone: the words of a.pdf are also in copy/a.pdf. So when there is
            anything to clear, the entries to keep are written again in place of them all, in one commit. Nothing is
            read from the PDFs or embedded again, as each entry holds all of its fields.
            """
            searcher = await self.searcher
            if not searcher.num_docs:
                return
            hits = searcher.search(Query.all_query(), searcher.num_docs).hits
            entries = [
                {field: values[0] for field, values in searcher.doc(address).to_dict().items()}
                for _score, address in hits
            ]
            kept = entries_to_keep(entries, await self.index_files, self.filehash)
            if len(kept) == len(entries):
                return
            self.unsaved = [("clear", None)] + [("add", entry) for entry in kept]
            await self.try_write(self.write_unsaved)
            await self.save_index()

    return LockCappedSearchIndex


def summarize_exception_messages(error: BaseException) -> list[str]:
    """Flatten nested exception groups into a stable list of leaf messages."""
    if isinstance(error, BaseExceptionGroup):
        messages = []
        for child in error.exceptions:
            messages.extend(summarize_exception_messages(child))
        return messages
    return [str(error)]


async def clear_leftover_entries(search_index_class, index_dir: Path) -> None:
    """Clear the search entries of PDFs an index no longer lists, if there is an index (see drop_leftover_entries).

    The entries only crowd out other results, so a failure is reported and does not end the rebuild.
    """
    if not (index_dir / "index" / "meta.json").exists():
        return
    index = search_index_class(index_name=index_dir.name, index_directory=index_dir.parent)
    try:
        await index.drop_leftover_entries()
    except Exception as error:
        print(f"Could not clear the search entries of removed PDFs; the next rebuild tries again: {error}")
    finally:
        release_writer(index)


def get_active_index_dir() -> Path:
    """Return the folder of the index PaperQA uses with the current settings."""
    return Path(settings.agent.index.index_directory) / index_folders.active_name(settings)


def drop_from_file_list(index_dir: Path, choose) -> int:
    """Take PDFs off an index's file list, so the rebuild indexes them again, and return how many there were.

    choose is given the file list and returns the PDFs to take off it. A list that cannot be read is left alone.
    """
    file_index = index_dir / "files.zip"
    if not file_index.exists():
        return 0
    try:
        index_files = pickle.loads(zlib.decompress(file_index.read_bytes()))
    except Exception:
        return 0

    dropped = choose(index_files)
    if dropped:
        remaining = {file: status for file, status in index_files.items() if file not in dropped}
        file_index.write_bytes(zlib.compress(pickle.dumps(remaining)))
    return len(dropped)


def clear_failed_documents_from_active_index(index_dir: Path) -> int:
    """Remove stale failed-document markers so rebuilds can retry those PDFs."""
    return drop_from_file_list(
        index_dir, lambda files: {file for file, status in files.items() if status == FAILED_DOCUMENT_ADD_ID}
    )


def clear_documents_without_text(index_dir: Path) -> int:
    """Take the PDFs whose stored text is missing off the file list, as PaperQA skips every PDF listed (#231)."""
    return drop_from_file_list(index_dir, lambda files: files_without_text(index_dir, files))


def describe_lost_text(count: int) -> str:
    """Say how many listed PDFs had no stored text. They count as not indexed, so they are in the estimate."""
    if count == 1:
        return "1 PDF in the index had lost its stored text and is indexed again if it is still in scope."
    return f"{count} PDFs in the index had lost their stored text and are indexed again if they are still in scope."


def print_missing_listed(missing: list[str]) -> None:
    """Name each paper list row whose PDF is not in the PDF folder."""
    for file_location in missing:
        print(f"NOT IN FOLDER: {file_location}")


def stopped_before_building() -> bool:
    """Say whether the build ended before PaperQA changed the index, because the PDF folder or PDFs in it had
    disappeared, and print a message saying so when it did."""
    if run_state["folder_gone"] and not run_state["listed"]:
        run_state["exit_code"] = rebuild_client.NO_FOLDER_EXIT_CODE
        print(run_state["folder_gone"])
    elif run_state["exit_code"] == rebuild_client.PDFS_GONE_EXIT_CODE:
        for pdf in run_state["skipped"]:
            print(f"MISSING: {pdf}")
        print(rebuild_client.describe_pdfs_gone(len(run_state["skipped"])))
    else:
        return False
    print(NOTHING_CHANGED_NOTE)
    return True


def count_left(index_dir: Path) -> int:
    """Return how many of the PDFs the last check saw are not in the index, leaving out those that failed or were
    skipped. Does not look in the PDF folder, which has disappeared when this is asked."""
    return len(run_state["checked"] - get_index_entries(index_dir) - set(run_state["skipped"]))


async def async_main(files_in_scope: set[str] | None = None, files_to_index: list[str] = ()):
    """Rebuild the PaperQA directory index and print a short before/after status summary.

    files_in_scope is what the last check of the PDF folder found, and files_to_index the PDFs the estimate counted.
    """
    active_index_dir = get_active_index_dir()
    allowed_paths = get_allowed_paths()
    if allowed_paths:
        # A row whose PDF is not in the folder is never indexed, so it is named instead of counted (#187).
        missing = get_missing_listed_files(
            get_files_in_scope(PAPER_DIR) if files_in_scope is None else files_in_scope
        )
        print(f"Manifest PDFs: {len(allowed_paths) - len(missing)}")
        if missing:
            print(f"Manifest rows without a PDF in the folder: {len(missing)}")
        print_missing_listed(missing)
    else:
        print("Manifest PDFs: no paper list in use; indexing all PDFs under PAPER_DIR")
    print(f"Indexed before run: {get_indexed_doc_count(index_dir=active_index_dir)}")
    cleared_failed_documents = clear_failed_documents_from_active_index(active_index_dir)
    if cleared_failed_documents:
        print(f"Retrying {cleared_failed_documents} previously failed PDFs in the active index.")
    lost_text = clear_documents_without_text(active_index_dir)
    if lost_text:
        print(describe_lost_text(lost_text))
    rebuild_error = None
    stop_state["skipped"] = 0
    run_state.update(new_run_state())
    if files_in_scope is not None:
        run_state["checked"] = set(files_in_scope)
        for pdf in sorted(set(files_to_index) - files_in_scope):
            note_skipped(pdf)
    paperqa_search = importlib.import_module("paperqa.agents.search")
    original_process_file = paperqa_search.process_file
    original_search_index = paperqa_search.SearchIndex
    capped_search_index = lock_capped_index(original_search_index)
    # Before the build too, so a PDF indexed again does not end up with its old entry beside the new one.
    await clear_leftover_entries(capped_search_index, active_index_dir)
    paperqa_search.process_file = stop_between_pdfs(original_process_file)
    paperqa_search.SearchIndex = capped_search_index
    original_aadd = Docs.aadd
    Docs.aadd = mark_started(original_aadd)
    index_settings = settings.agent.index
    original_files_filter = index_settings.files_filter
    index_settings.files_filter = note_listed(original_files_filter)
    try:
        with contextlib.suppress(_RemovalStopped):
            await get_directory_index(settings=settings, build=True)
        compare_listing()
    except* Exception as exc_group:
        rebuild_error = exc_group
        # An error from a folder that has disappeared, such as one raised while PaperQA lists it.
        note_gone([])
    finally:
        index_settings.files_filter = original_files_filter
        paperqa_search.process_file = original_process_file
        paperqa_search.SearchIndex = original_search_index
        Docs.aadd = original_aadd
        # A writer left by a failed write keeps the folder's writer lock until the process ends.
        for search_index in capped_search_index.opened:
            release_writer(search_index)
    if stopped_before_building():
        return
    await clear_leftover_entries(capped_search_index, active_index_dir)
    if stop_state["skipped"]:
        print(
            f"Stopped at your request: {stop_state['skipped']} PDFs were not started. "
            "PDFs already started were finished and saved."
        )
    failed_files = get_failed_files(index_dir=active_index_dir)
    if rebuild_error and failed_files:
        print("Rebuild stopped with parser/indexing errors; recorded failed PDFs will be reported below.")
    elif rebuild_error:
        print("Rebuild stopped with parser/indexing errors before any failed PDFs were recorded.")
        for message in summarize_exception_messages(rebuild_error):
            print(f"ERROR: {message}")
    indexed_after = get_indexed_doc_count(index_dir=active_index_dir)
    if indexed_after:
        # The app compares later settings changes with this index.
        index_record.remember(settings, active_index_dir)
    print(f"Indexed after run: {indexed_after}")
    print(f"Failed PDFs: {len(failed_files)}")
    for file_location in failed_files:
        print(f"FAILED: {file_location}")
    if run_state["skipped"]:
        print(rebuild_client.describe_skipped(len(run_state["skipped"])))
        for pdf in run_state["skipped"]:
            print(f"SKIPPED: {pdf}")
    if run_state["folder_gone"]:
        run_state["exit_code"] = rebuild_client.FOLDER_GONE_EXIT_CODE
        print(rebuild_client.describe_folder_gone(PAPER_DIR, count_left(active_index_dir)))
    elif rebuild_error:
        # PaperQA's build stops every PDF still to do once one of them raises, so those are not indexed.
        run_state["failed"] = True
        left = len(get_files_to_index(active_index_dir))
        print(f"The rebuild did not finish: {left} PDFs are not indexed yet. Run it again to carry on.")


def cost_kind(response) -> str:
    """Say which kind of call a response's cost belongs to: embeddings, enrichment, or reading a citation.

    Apart from embeddings and enrichment, the only calls a rebuild makes are the two that read the citation of
    a PDF without a row in the paper list.
    """
    if isinstance(response, litellm.EmbeddingResponse):
        return "embeddings"
    return "enrichment" if enriching.get() else "citations"


class CostCounter:
    """Add up the cost PaperQA's model client tracks for each call, and the tokens each response reported, by kind
    of call.

    The tracker adds each call's cost to its running total, worked out from LiteLLM's price list, then calls back
    with the response, so the cost of the call is what the total has grown by since the last call back. It calls
    back only for a response that reports its usage.
    """

    def __init__(self, tracker=GLOBAL_COST_TRACKER):
        self.tracker = tracker
        self.seen = tracker.lifetime_cost_usd
        self.costs = rebuild_client.empty_costs()
        self.usage = rebuild_client.empty_usage()

    async def __call__(self, response) -> None:
        cost = self.tracker.lifetime_cost_usd - self.seen
        self.seen = self.tracker.lifetime_cost_usd
        kind = cost_kind(response)
        self.costs[kind] += cost
        usage = self.usage[kind]
        usage["calls"] += 1
        # An embedding response reports no reply tokens.
        reported = getattr(response, "usage", None)
        usage["prompt_tokens"] += getattr(reported, "prompt_tokens", 0) or 0
        usage["completion_tokens"] += getattr(reported, "completion_tokens", 0) or 0
        # A PDF with an answered call made paid calls, even if it is cancelled before its reading ends.
        if reading_pdf.get():
            note_started(reading_pdf.get())


def mark_enrichment(make_media_enricher):
    """Wrap PaperQA's maker of picture describers, so the calls each describer makes are marked as enrichment."""

    def make(settings):
        describe = make_media_enricher(settings)

        async def describe_and_mark(parsed_text):
            token = enriching.set(True)
            try:
                return await describe(parsed_text)
            finally:
                enriching.reset(token)

        return describe_and_mark

    return make


def started_files(files: list[str]) -> list[str]:
    """Return those of the PDFs to index that this rebuild started."""
    started = set(run_state["started"])
    return [file for file in files if file in started]


def estimate_started(files: list[str], before):
    """Return the estimate for the PDFs to index that this rebuild started: the one made before it when it started
    them all, or one worked out again for those alone after a stop, a failure or a skipped PDF. Makes no paid
    calls."""
    chosen = started_files(files)
    if len(chosen) == len(files):
        return before
    if run_state["folder_gone"]:
        # The PDFs cannot be read again, and reading none of them would look like PDFs with no text.
        return None
    try:
        return rebuild_estimate.estimate_files(settings, PAPER_DIR, chosen, local=bool(local_llm.load_config()))
    except Exception as error:
        print(f"{ESTIMATE_AGAIN_FAILED} {error}")
        return None


def estimate_record(result) -> dict | None:
    """Return an estimate's tokens and cost for each kind of call, as the record the comparison reads.

    When none of the PDFs to index could be read, their tokens are not known, rather than 0.
    """
    if result is None:
        return None
    known = bool(result.read) or not result.pdfs
    parts = {
        "embeddings": (result.embedding_tokens, result.embedding_cost),
        "citations": (result.citation_tokens, result.citation_cost),
        "enrichment": (result.enrichment_tokens, result.enrichment_cost),
    }
    return {"pdfs": result.pdfs} | {
        kind: {"tokens": tokens if known else None, "cost": cost} for kind, (tokens, cost) in parts.items()
    }


def report_costs(costs: dict[str, float], usage: dict | None = None, estimate=None) -> None:
    """Print what the rebuild cost and how it compares with the estimate, and write both where the app asked for
    them, when it did."""
    comparison = {"usage": usage or rebuild_client.empty_usage(), "estimate": estimate_record(estimate)}
    print(rebuild_client.describe_cost(costs))
    print(rebuild_client.format_comparison(costs, comparison))
    cost_file = os.environ.get(rebuild_client.COST_ENV)
    if cost_file:
        Path(cost_file).write_text(json.dumps(costs | comparison), encoding="utf-8")


async def rebuild_counting_costs(
    files: list[str] = (), before=None, files_in_scope: set[str] | None = None
) -> None:
    """Rebuild the index and report what it cost by LiteLLM's price list, against the estimate made before it for
    these PDFs, even if it fails part way. files_in_scope is what the last check of the PDF folder found."""
    counter = CostCounter()
    GLOBAL_COST_TRACKER.add_callback(counter)
    # Off by default; the calls PaperQA makes from here on are counted.
    enable_cost_tracking()
    original_enricher = Settings.make_media_enricher
    Settings.make_media_enricher = mark_enrichment(original_enricher)
    try:
        await async_main(files_in_scope, files)
    finally:
        Settings.make_media_enricher = original_enricher
        GLOBAL_COST_TRACKER._callbacks.remove(counter)
        # Nothing was paid when nothing was built.
        if run_state["exit_code"] not in NOTHING_BUILT_EXIT_CODES:
            report_costs(counter.costs, counter.usage, estimate_started(list(files), before))


def print_anyway(line: str) -> None:
    """Print a line naming PDFs, escaping the characters of a name that the terminal's encoding does not have, so
    such a name never stops a rebuild."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(line.encode(encoding, errors="backslashreplace").decode(encoding))


def describe_removed(files: list[str]) -> str | None:
    """Say which PDFs this rebuild will take out of the index, or return None when there are none."""
    if not files:
        return None
    are = "1 PDF in the index is" if len(files) == 1 else f"{len(files)} PDFs in the index are"
    names = ", ".join(files[:REMOVED_NAMES_SHOWN])
    hidden = len(files) - REMOVED_NAMES_SHOWN
    return (
        f"{are} no longer in the PDF folder or in scope, so this rebuild removes "
        f"{'it' if len(files) == 1 else 'them'} from the index: {names}" + (f" and {hidden} more" if hidden > 0 else "")
    )


def print_estimate(files_in_scope: set[str]):
    """Print which PDFs the rebuild removes from the index, if any, the rough cost and time of indexing the PDFs that
    are not in it yet, and the identical PDFs in the library, and return the PDFs to index and the estimate. Makes
    no paid calls.

    files_in_scope is what the check before it found, as the folder can be on a slow synced drive.
    """
    active_index_dir = get_active_index_dir()
    removed = describe_removed(get_out_of_scope_files(active_index_dir, files_in_scope=files_in_scope))
    if removed:
        print_anyway(removed)
    files = get_files_to_index(active_index_dir, files_in_scope=files_in_scope)
    result = rebuild_estimate.estimate_files(
        settings, PAPER_DIR, files, local=bool(local_llm.load_config()), in_scope=files_in_scope
    )
    print(ESTIMATE_HEADING)
    for line in rebuild_estimate.describe(result):
        print(f"- {line}")
    print(f"- {openai_use.describe_rebuild(settings)}")
    if result.identical:
        for line in identical_pdfs.describe(result.identical, paper_list=bool(get_allowed_paths())):
            print_anyway(line)
    return files, result


def folder_missing() -> bool:
    """Say whether the PDF folder is missing, and print a message naming it when it is."""
    message = rebuild_client.describe_missing_folder(PAPER_DIR)
    if message:
        print(message)
        print(NOTHING_CHANGED_NOTE)
    return bool(message)


def check_folder() -> tuple[int | None, set[str]]:
    """Return the PDFs in scope in the PDF folder, with the exit code to stop with when a build would find none,
    and so empty the index, or None. Prints a message saying why when it is to stop."""
    if folder_missing():
        return rebuild_client.NO_FOLDER_EXIT_CODE, set()
    files_in_scope = get_files_in_scope(PAPER_DIR)
    if files_in_scope:
        return None, files_in_scope
    print_missing_listed(get_missing_listed_files(files_in_scope))
    _manifest_scope, recurse = saved_scope()
    print(rebuild_client.describe_no_pdfs(PAPER_DIR, len(get_allowed_paths()), recurse))
    print(NOTHING_CHANGED_NOTE)
    return rebuild_client.NO_PDFS_EXIT_CODE, set()


def choose_library(name: str | None) -> libraries.Library:
    """Rebuild the named library instead of the one last chosen in the app, without changing that one (#199).

    Raises ValueError for a library that doesn't exist.
    """
    global settings, PAPER_DIR
    if not name:
        return LIBRARY
    library = libraries.find(name, FIRST_LIBRARY)
    use_library(library)
    settings, PAPER_DIR = build_settings(), library.paper_dir
    return library


def main(argv: list[str] | None = None) -> int:
    """Run the async rebuild workflow from console-script entry points, with the estimate before it and the cost after."""
    parser = argparse.ArgumentParser(prog="pdf-research-rebuild", allow_abbrev=False)
    parser.add_argument("--library")
    # An argument it doesn't know stops it here, before anything is paid for (#227).
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        library = choose_library(args.library)
    except ValueError as exc:
        print(exc)
        print("\n".join(libraries.describe(FIRST_LIBRARY)))
        return 2
    print(f"Library: {library.name}")
    exit_code, files_in_scope = check_folder()
    if exit_code is not None:
        return exit_code
    files, before = print_estimate(files_in_scope)
    # The estimate reads PDFs, which can take a while, and the folder or its PDFs may have gone since.
    exit_code, files_in_scope = check_folder()
    if exit_code is not None:
        return exit_code
    asyncio.run(rebuild_counting_costs(files, before, files_in_scope))
    if run_state["exit_code"] is not None:
        return run_state["exit_code"]
    if run_state["failed"]:
        return rebuild_client.FAILED_EXIT_CODE
    return rebuild_client.STOPPED_EXIT_CODE if stop_state["skipped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
