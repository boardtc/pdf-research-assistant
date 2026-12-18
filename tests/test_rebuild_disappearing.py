"""Rebuilds whose PDFs or PDF folder disappear part way (#214), and what a stopped rebuild says is left (#225): real
PaperQA indexing and real bootstrap on scratch folders, with only PaperQA's reading of a PDF faked, so nothing is paid.
"""

import asyncio
import importlib
import json
import pickle
import shutil
import sys
import uuid
import zlib
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULES = ("pdf_research_assistant.bootstrap", "pdf_research_assistant.rebuild")


class Library:
    """A scratch library. `on_read` is called with each PDF's path before it is read, and `before_listing` once, after
    the rebuild's last check of the folder and before PaperQA lists it."""

    def __init__(self, root: Path, module, monkeypatch):
        self.root, self.module, self.monkeypatch = root, module, monkeypatch
        self.folder = root / "papers"
        self.skipped_file = root / "index" / module.rebuild_client.SKIPPED_NAME
        self.cost_file = root / "index" / module.rebuild_client.COST_NAME
        self.on_read = self.before_listing = lambda *args: None
        self.read = []
        self.estimated = []

    def add(self, *names: str) -> None:
        for name in names:
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"text of {name}".encode())

    def remove(self, *names: str) -> None:
        for name in names:
            (self.folder / name).unlink()

    def move_folder_away(self, *args) -> None:
        # Windows refuses this while another program has one of the PDFs open, such as a virus scanner.
        self.module.rebuild_estimate.while_locked(lambda: self.folder.rename(self.root / "unplugged"))

    def files(self) -> dict:
        """Return the index's file list, with paths written with forward slashes."""
        file_list = self.module.get_active_index_dir() / "files.zip"
        if not file_list.exists():
            return {}
        entries = pickle.loads(zlib.decompress(file_list.read_bytes()))
        return {name.replace("\\", "/"): status for name, status in entries.items()}

    def searchable(self) -> list[str]:
        """Return the PDFs the search index itself holds."""
        from tantivy import Index

        index = Index.open(str(self.module.get_active_index_dir() / "index"))
        searcher = index.searcher()
        hits = searcher.search(index.parse_query("*"), 100).hits
        return sorted(searcher.doc(address)["file_location"][0].replace("\\", "/") for _score, address in hits)

    def rebuild(self) -> tuple[int, list[str]]:
        """Run the command, and return its exit code and the lines it printed."""
        self.read.clear()
        self.estimated.clear()
        for file in (self.skipped_file, self.cost_file):
            file.unlink(missing_ok=True)
        with mock.patch("builtins.print") as print_mock:
            code = self.module.main([])
        lines = [line for call in print_mock.call_args_list for line in str(call.args[0]).split("\n")]
        return code, lines

    def skipped(self) -> list[str]:
        return self.module.rebuild_client.read_skipped(self.skipped_file)


@pytest.fixture
def library(monkeypatch, request):
    from paperqa.docs import Docs
    from paperqa.types import Doc, Text

    def forget_modules():
        """Leave no trace of the real bootstrap for other tests, which put a fake one in its place."""
        package = importlib.import_module("pdf_research_assistant")
        for name in MODULES:
            sys.modules.pop(name, None)
            if hasattr(package, name.rpartition(".")[2]):
                delattr(package, name.rpartition(".")[2])

    root = PROJECT_ROOT / "tests" / ".tmp" / str(uuid.uuid4())
    (root / "papers").mkdir(parents=True)
    (root / "index").mkdir()
    monkeypatch.setenv("PAPER_DIR", str(root / "papers"))
    monkeypatch.setenv("INDEX_DIR", str(root / "index"))
    monkeypatch.setenv("MANIFEST_PATH", str(root / "manifest.csv"))
    forget_modules()
    request.addfinalizer(lambda: shutil.rmtree(root, ignore_errors=True))
    request.addfinalizer(forget_modules)
    module = importlib.import_module("pdf_research_assistant.rebuild")
    made = Library(root, module, monkeypatch)
    monkeypatch.setenv(module.rebuild_client.SKIPPED_ENV, str(made.skipped_file))
    monkeypatch.setenv(module.rebuild_client.COST_ENV, str(made.cost_file))
    monkeypatch.setenv(module.rebuild_client.STOP_ENV, str(root / "index" / "rebuild.stop"))

    async def read_pdf(docs, path, **kwargs):
        name = Path(path).relative_to(made.folder).as_posix()
        made.on_read(name)
        text = Path(path).read_text()
        made.read.append(name)
        doc = Doc(docname=name, dockey=name, citation=name)
        docs.docs[name] = doc
        docs.texts.append(Text(text=text, name=name, doc=doc))
        # Where PaperQA waits for the embeddings.
        await asyncio.sleep(0)

    def estimate_files(settings, paper_dir, files, local=False, in_scope=None):
        made.estimated.append(list(files))
        return module.rebuild_estimate.RebuildEstimate(
            pdfs=len(files), read=0, pages=0, embedding_model="text-embedding-3-small", embedding_tokens=0,
            embedding_cost=0.0, citation_pdfs=0, citation_model="gpt-4o-mini", citation_cost=0.0,
            enrichment_model=None, pictures=0, enrichment_cost=0.0, seconds=0.0,
        )

    clear_failed = module.clear_failed_documents_from_active_index

    def clear_failed_then_change_the_folder(index_dir):
        made.before_listing()
        return clear_failed(index_dir)

    monkeypatch.setattr(Docs, "aadd", read_pdf)
    monkeypatch.setattr(module.rebuild_estimate, "estimate_files", estimate_files)
    monkeypatch.setattr(module.rebuild_estimate, "describe", lambda result: [])
    monkeypatch.setattr(module, "clear_failed_documents_from_active_index", clear_failed_then_change_the_folder)
    monkeypatch.setattr(module, "index_record", mock.Mock())
    return made


def remove_one_waiting(library, names) -> list[str]:
    """Delete one of these PDFs, not the one being read, as the first is read. Returns the list it is named in."""
    removed = []

    def on_read(reading):
        if not removed:
            removed.append(next(name for name in names if name != reading))
            library.remove(removed[0])

    library.on_read = on_read
    return removed


# One PDF disappears


@pytest.mark.integration
def test_a_pdf_gone_before_its_turn_is_skipped_and_named_and_the_others_are_indexed(library):
    old, new = ["old/1.pdf", "old/2.pdf"], ["new/a.pdf", "new/b.pdf", "new/c.pdf", "new/d.pdf"]
    library.add(*old)
    assert library.rebuild()[0] == 0
    library.add(*new)
    removed = remove_one_waiting(library, new)

    code, lines = library.rebuild()

    left = sorted({*old, *new} - set(removed))
    assert code == 0
    assert sorted(library.files()) == library.searchable() == left
    assert "ERROR" not in library.files().values()
    assert "Failed PDFs: 0" in lines
    place = lines.index(library.module.rebuild_client.describe_skipped(1))
    assert lines[place + 1] == f"SKIPPED: {removed[0]}"
    assert library.skipped() == removed
    # It cost nothing, so the estimate is worked out again for the PDFs that were read.
    assert library.estimated == [sorted(new), sorted(set(new) - set(removed))]


@pytest.mark.integration
def test_nothing_is_said_about_skipped_pdfs_when_none_disappeared(library):
    library.add("a.pdf")

    code, lines = library.rebuild()

    assert code == 0
    assert not any("SKIPPED" in line or "no longer in the PDF folder" in line for line in lines)
    assert not library.skipped_file.exists()


@pytest.mark.integration
def test_a_skipped_pdf_is_indexed_by_a_later_rebuild_once_it_is_back(library):
    library.add("a.pdf", "b.pdf")
    removed = remove_one_waiting(library, ["a.pdf", "b.pdf"])
    library.rebuild()
    library.add(*removed)

    code, _lines = library.rebuild()

    assert code == 0
    assert library.read == removed
    assert library.searchable() == ["a.pdf", "b.pdf"]
    assert library.skipped() == []


@pytest.mark.integration
def test_a_new_pdf_gone_before_paperqa_lists_the_folder_is_skipped_and_named(library):
    library.add("old.pdf")
    library.rebuild()
    library.add("a.pdf", "b.pdf")
    library.before_listing = lambda: library.remove("a.pdf")

    code, lines = library.rebuild()

    assert code == 0
    assert library.searchable() == ["b.pdf", "old.pdf"]
    assert "SKIPPED: a.pdf" in lines
    assert library.skipped() == ["a.pdf"]


@pytest.mark.integration
def test_a_new_pdf_gone_during_the_estimate_is_skipped_and_named(library):
    library.add("a.pdf", "b.pdf")
    estimate = library.module.print_estimate

    def estimate_then_remove(files_in_scope):
        result = estimate(files_in_scope)
        library.remove("b.pdf")
        return result

    library.monkeypatch.setattr(library.module, "print_estimate", estimate_then_remove)

    code, lines = library.rebuild()

    assert code == 0
    assert library.searchable() == ["a.pdf"]
    assert "SKIPPED: b.pdf" in lines


@pytest.mark.integration
def test_every_pdf_gone_before_its_turn_is_skipped_while_the_folder_is_still_there(library):
    library.add("a.pdf", "b.pdf")

    def empty_the_folder(reading):
        for path in library.folder.glob("*.pdf"):
            path.unlink()

    library.on_read = empty_the_folder

    code, _lines = library.rebuild()

    assert code == 0
    assert library.files() == {}
    assert sorted(library.skipped()) == ["a.pdf", "b.pdf"]


@pytest.mark.integration
def test_a_pdf_that_failed_before_and_is_gone_at_its_turn_does_not_stay_as_failed(library):
    library.add("a.pdf", "b.pdf")

    def fail(name):
        if name == "a.pdf":
            raise ValueError("Could not read document. Is it empty?")

    library.on_read = fail
    assert library.rebuild()[0] == 0
    assert library.files()["a.pdf"] == "ERROR"

    library.on_read = lambda name: library.remove(name)
    code, lines = library.rebuild()

    assert code == 0
    assert "Retrying 1 previously failed PDFs in the active index." in lines
    assert "SKIPPED: a.pdf" in lines
    assert sorted(library.files()) == ["b.pdf"]


@pytest.mark.integration
def test_a_pdf_that_cannot_be_read_but_is_still_there_still_fails(library):
    library.add("a.pdf", "b.pdf")

    def fail(name):
        if name == "a.pdf":
            raise ValueError("Could not read document. Is it empty?")

    library.on_read = fail

    code, lines = library.rebuild()

    assert code == 0
    assert "FAILED: a.pdf" in lines
    assert library.skipped() == []


@pytest.mark.integration
def test_an_error_that_is_not_about_a_missing_pdf_still_ends_the_rebuild(library):
    library.add("a.pdf", "b.pdf")

    def fail(name):
        raise RuntimeError("Incorrect API key provided")

    library.on_read = fail

    code, lines = library.rebuild()

    assert code == library.module.rebuild_client.FAILED_EXIT_CODE
    assert any(line.startswith("The rebuild did not finish: ") for line in lines)
    assert library.skipped() == []


@pytest.mark.integration
def test_a_stop_still_works_after_a_pdf_was_skipped(library):
    names = ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]
    library.add(*names)
    stop = library.root / "index" / "rebuild.stop"
    started = []

    def on_read(name):
        started.append(name)
        if len(started) == 1:
            library.remove(name)
        else:
            stop.write_text("stop", encoding="utf-8")

    library.on_read = on_read

    code, lines = library.rebuild()

    assert code == library.module.rebuild_client.STOPPED_EXIT_CODE
    assert library.skipped() == started[:1]
    assert library.searchable() == started[1:2]
    assert f"SKIPPED: {started[0]}" in lines


# Stopping a rebuild when the index already holds some of the PDFs (#225)


def list_in_name_order(library) -> None:
    """Have PaperQA take the PDFs in the order of their names, as what a stop turns away depends on their order."""
    import anyio

    rglob = anyio.Path.rglob

    async def sorted_rglob(self, pattern):
        for path in sorted([path async for path in rglob(self, pattern)], key=str):
            yield path

    library.monkeypatch.setattr(anyio.Path, "rglob", sorted_rglob)


def stop_while_reading(library, name: str) -> None:
    stop = library.root / "index" / "rebuild.stop"
    library.on_read = lambda reading: stop.write_text("stop", encoding="utf-8") if reading == name else None


def stopped_lines(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith("Stopped at your request")]


NOT_STARTED = "Stopped at your request: {} PDFs were not started. PDFs already started were finished and saved."


@pytest.mark.integration
def test_a_stop_counts_only_the_pdfs_the_index_does_not_hold(library):
    list_in_name_order(library)
    old = [f"old/{number}.pdf" for number in range(6)]
    library.add(*old)
    assert library.rebuild()[0] == 0
    library.add("new/a.pdf", "new/b.pdf", "new/c.pdf", "new/d.pdf")
    stop_while_reading(library, "new/b.pdf")

    code, lines = library.rebuild()

    assert code == library.module.rebuild_client.STOPPED_EXIT_CODE
    assert stopped_lines(lines) == [NOT_STARTED.format(2)]
    assert library.read == ["new/a.pdf", "new/b.pdf"]
    assert sorted(library.files()) == library.searchable() == ["new/a.pdf", "new/b.pdf", *old]
    assert "Failed PDFs: 0" in lines
    # The comparison is worked out again for the PDFs that were read.
    assert library.estimated[1:] == [["new/a.pdf", "new/b.pdf"]]


@pytest.mark.integration
def test_a_stop_with_only_indexed_pdfs_still_waiting_leaves_a_finished_rebuild(library):
    list_in_name_order(library)
    library.add("old/1.pdf", "old/2.pdf")
    library.rebuild()
    library.add("new/a.pdf")
    stop_while_reading(library, "new/a.pdf")

    code, lines = library.rebuild()

    assert code == 0
    assert stopped_lines(lines) == []
    assert library.searchable() == ["new/a.pdf", "old/1.pdf", "old/2.pdf"]


@pytest.mark.integration
def test_a_stop_before_any_pdf_starts_counts_every_pdf_to_index_and_one_that_failed_before(library):
    library.add("fails.pdf", "old.pdf")

    def fail(name):
        if name == "fails.pdf":
            raise ValueError("Could not read document. Is it empty?")

    library.on_read = fail
    library.rebuild()
    assert library.files()["fails.pdf"] == "ERROR"
    library.add("new.pdf")
    library.before_listing = lambda: (library.root / "index" / "rebuild.stop").write_text("stop", encoding="utf-8")

    code, lines = library.rebuild()

    assert code == library.module.rebuild_client.STOPPED_EXIT_CODE
    assert stopped_lines(lines) == [NOT_STARTED.format(2)]
    assert library.read == []
    assert library.searchable() == ["old.pdf"]
    # Neither is recorded as failed, so a later rebuild still has both to index.
    assert "ERROR" not in library.files().values()


@pytest.mark.integration
def test_a_failed_write_is_still_tried_again_when_a_pdf_was_skipped(library):
    library.add("a.pdf", "b.pdf", "c.pdf")
    removed = remove_one_waiting(library, ["a.pdf", "b.pdf", "c.pdf"])
    library.monkeypatch.setattr(library.module, "WRITE_RETRY_PAUSE_SECONDS", 0.2)
    from paperqa.agents.search import SearchIndex

    add_document, fails = SearchIndex.add_document, [ValueError("IoError: Access is denied")]

    async def fail_once(self, *args, **kwargs):
        if fails:
            raise fails.pop()
        return await add_document(self, *args, **kwargs)

    library.monkeypatch.setattr(SearchIndex, "add_document", fail_once)

    code, lines = library.rebuild()

    assert code == 0
    assert any(line.startswith("Writing the index failed; trying again") for line in lines)
    assert library.searchable() == sorted({"a.pdf", "b.pdf", "c.pdf"} - set(removed))


# The whole folder disappears


@pytest.mark.integration
def test_the_folder_gone_while_pdfs_are_read_stops_the_rebuild_and_keeps_what_was_indexed(library):
    library.add("a.pdf", "b.pdf", "c.pdf", "d.pdf")

    def on_read(name):
        if library.read:
            library.move_folder_away()

    library.on_read = on_read

    code, lines = library.rebuild()

    client = library.module.rebuild_client
    assert code == client.FOLDER_GONE_EXIT_CODE
    assert len(library.read) == 1
    assert library.searchable() == library.read
    assert client.describe_folder_gone(library.folder, 3) in lines
    # The PDFs left are not each reported as skipped or failed.
    assert library.skipped() == []
    assert "Failed PDFs: 0" in lines
    assert not any(line.startswith("The rebuild did not finish") for line in lines)
    # Their PDFs cannot be read again for a new estimate, so there is none to compare with.
    assert len(library.estimated) == 1
    assert json.loads(library.cost_file.read_text(encoding="utf-8"))["estimate"] is None


@pytest.mark.integration
def test_pdfs_skipped_before_the_folder_went_are_not_counted_as_left(library):
    library.add("a.pdf", "b.pdf", "c.pdf")
    started = []

    def on_read(name):
        started.append(name)
        library.remove(name) if len(started) == 1 else library.move_folder_away()

    library.on_read = on_read

    code, lines = library.rebuild()

    client = library.module.rebuild_client
    assert code == client.FOLDER_GONE_EXIT_CODE
    assert library.skipped() == started[:1]
    assert client.describe_folder_gone(library.folder, 2) in lines


@pytest.mark.parametrize("recurse", [True, False])
@pytest.mark.integration
def test_the_folder_gone_before_paperqa_lists_it_removes_nothing(library, recurse):
    library.add("a.pdf", "b.pdf")
    library.module.settings.agent.index.recurse_subdirectories = recurse
    library.rebuild()
    before = library.files()
    library.before_listing = library.move_folder_away

    code, lines = library.rebuild()

    client = library.module.rebuild_client
    assert code == client.NO_FOLDER_EXIT_CODE
    assert library.files() == before
    assert library.searchable() == ["a.pdf", "b.pdf"]
    assert lines[-2:] == [client.describe_missing_folder(library.folder), library.module.NOTHING_CHANGED_NOTE]
    # Nothing was paid, so there is no cost to report.
    assert not library.cost_file.exists()


@pytest.mark.integration
def test_the_folder_gone_before_paperqa_lists_it_is_reported_when_the_index_is_empty(library):
    library.add("a.pdf")
    library.before_listing = library.move_folder_away

    code, _lines = library.rebuild()

    assert code == library.module.rebuild_client.NO_FOLDER_EXIT_CODE
    assert library.files() == {}


@pytest.mark.unit
def test_an_error_while_the_folder_is_listed_is_put_down_to_the_folder_when_it_has_gone(library):
    library.add("a.pdf", "b.pdf")

    async def list_one_then_lose_the_drive(settings, build):
        settings.agent.index.files_filter(library.folder / "a.pdf")
        library.move_folder_away()
        raise OSError("The device is not ready")

    library.monkeypatch.setattr(library.module, "get_directory_index", list_one_then_lose_the_drive)

    code, lines = library.rebuild()

    client = library.module.rebuild_client
    # The lines name the real error if moving the folder failed.
    assert code == client.FOLDER_GONE_EXIT_CODE, "\n".join(lines)
    assert "ERROR: The device is not ready" in lines
    assert client.describe_folder_gone(library.folder, 2) in lines


# Indexed PDFs disappear between the last check and PaperQA's listing


@pytest.mark.parametrize("gone", [["a.pdf", "b.pdf", "sub/c.pdf"], ["a.pdf", "sub/c.pdf"], ["sub/c.pdf"]])
@pytest.mark.integration
def test_indexed_pdfs_gone_since_the_last_check_stop_the_rebuild_before_anything_is_removed(library, gone):
    library.add("a.pdf", "b.pdf", "sub/c.pdf", "deleted.pdf")
    library.rebuild()
    # Deleted before the rebuild, so on its own it would be removed.
    library.remove("deleted.pdf")
    library.add("new.pdf") if len(gone) < 3 else None
    before = library.files()
    library.before_listing = lambda: library.remove(*gone)

    code, lines = library.rebuild()

    client = library.module.rebuild_client
    assert code == client.PDFS_GONE_EXIT_CODE
    assert library.files() == before
    assert library.searchable() == ["a.pdf", "b.pdf", "deleted.pdf", "sub/c.pdf"]
    assert library.read == []
    assert [line for line in lines if line.startswith("MISSING: ")] == [f"MISSING: {name}" for name in gone]
    # The message comes last, so a long list doesn't push it out of the end of the log.
    assert lines[-2:] == [client.describe_pdfs_gone(len(gone)), library.module.NOTHING_CHANGED_NOTE]
    assert library.skipped() == gone
    assert not library.cost_file.exists()


@pytest.mark.integration
def test_nothing_is_removed_when_every_pdf_the_last_check_saw_is_gone_even_if_none_was_indexed(library):
    library.add("deleted.pdf")
    library.rebuild()
    library.remove("deleted.pdf")
    library.add("new.pdf")
    library.before_listing = lambda: library.remove("new.pdf")

    code, _lines = library.rebuild()

    assert code == library.module.rebuild_client.PDFS_GONE_EXIT_CODE
    assert library.searchable() == ["deleted.pdf"]


@pytest.mark.integration
def test_a_new_pdf_gone_before_the_listing_still_lets_pdfs_deleted_before_the_rebuild_be_removed(library):
    # Only PDFs already in the index stop the removal: one that was never indexed has nothing to lose.
    library.add("a.pdf", "deleted.pdf")
    library.rebuild()
    library.remove("deleted.pdf")
    library.add("new.pdf")
    library.before_listing = lambda: library.remove("new.pdf")

    code, lines = library.rebuild()

    assert code == 0, "\n".join(lines)
    assert library.searchable() == ["a.pdf"]


@pytest.mark.integration
def test_pdfs_deleted_before_the_rebuild_are_still_removed(library):
    library.add("a.pdf", "b.pdf", "c.pdf")
    library.rebuild()
    library.remove("a.pdf", "b.pdf")

    code, _lines = library.rebuild()

    assert code == 0
    assert sorted(library.files()) == ["c.pdf"]
    assert library.skipped() == []


@pytest.mark.integration
def test_an_indexed_pdf_gone_after_the_listing_stays_until_the_next_rebuild(library):
    library.add("old.pdf")
    library.rebuild()
    library.add("new.pdf")
    library.on_read = lambda name: library.remove("old.pdf")

    code, _lines = library.rebuild()

    assert code == 0
    assert library.searchable() == ["new.pdf", "old.pdf"]
    library.on_read = lambda name: None
    assert library.rebuild()[0] == 0
    assert sorted(library.files()) == ["new.pdf"]


@pytest.mark.integration
def test_a_rebuild_lists_the_folder_no_more_often_than_before(library):
    """The last check's listing is kept, so a paper list no longer costs a listing of its own."""
    library.add("a.pdf")
    (library.root / "manifest.csv").write_text("file_location,citation\na.pdf,A\n", encoding="utf-8")
    module = library.module
    listing = mock.Mock(side_effect=module.get_files_in_scope)
    library.monkeypatch.setattr(module, "get_files_in_scope", listing)

    code, lines = library.rebuild()

    assert code == 0
    assert "Manifest PDFs: 1" in lines
    # Before the estimate and after it.
    assert listing.call_count == 2


# The parts


@pytest.mark.integration
def test_the_files_filter_is_put_back_after_the_build(library):
    library.add("a.pdf")
    index_settings = library.module.settings.agent.index
    original = index_settings.files_filter

    library.rebuild()

    assert index_settings.files_filter is original


@pytest.mark.unit
def test_note_listed_keeps_only_the_files_paperqa_will_index(library):
    module = library.module
    module.run_state["listed"] = set()
    wrapped = module.note_listed(lambda path: path.suffix == ".pdf")

    assert wrapped(library.folder / "sub" / "a.pdf") is True
    assert wrapped(library.folder / "notes.txt") is False
    assert module.run_state["listed"] == {"sub/a.pdf"}


@pytest.mark.unit
def test_note_skipped_names_a_pdf_once_and_writes_nothing_without_a_file_to_write_to(library, monkeypatch):
    module = library.module
    module.run_state["skipped"] = []
    monkeypatch.delenv(module.rebuild_client.SKIPPED_ENV)

    module.note_skipped("a.pdf")
    module.note_skipped("a.pdf")

    assert module.run_state["skipped"] == ["a.pdf"]
    assert not library.skipped_file.exists()


@pytest.mark.unit
def test_note_skipped_goes_on_when_the_file_cannot_be_written(library, monkeypatch):
    module = library.module
    module.run_state["skipped"] = []
    monkeypatch.setattr(module.rebuild_estimate, "SAVE_RETRY_PAUSE_SECONDS", 0)
    # A folder cannot be written to as a file.
    monkeypatch.setenv(module.rebuild_client.SKIPPED_ENV, str(library.folder))

    module.note_skipped("a.pdf")

    assert module.run_state["skipped"] == ["a.pdf"]


@pytest.mark.unit
def test_paperqa_still_lists_the_folder_through_the_files_filter_then_removes_through_the_index():
    """What the check before removing relies on."""
    import inspect

    from paperqa.agents import search

    source = inspect.getsource(search.get_directory_index)
    assert source.index("files_filter(file)") < source.index("remove_from_index(extra_file)")
    assert source.index("remove_from_index(extra_file)") < source.index("process_file,")
