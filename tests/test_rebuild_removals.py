"""Rebuilds that take PDFs out of an index, and the repair of indexes that earlier removals damaged (#231): real PaperQA
indexing on scratch folders, with only PaperQA's reading of a PDF faked, so nothing is paid.
"""

import asyncio
import pickle
import shutil
import sys
import zlib
from pathlib import Path
from unittest import mock

import pytest

from test_rebuild_disappearing import library  # noqa: F401 (a fixture)
from helpers import write_files_zip

FIELDS = ["file_location", "body", "title", "year"]


def active_index(library, index_class=None):
    """Open the library's index as a question does, or as the given class."""
    from paperqa.agents.search import SearchIndex

    folder = library.module.get_active_index_dir()
    return (index_class or SearchIndex)(fields=FIELDS, index_name=folder.name, index_directory=folder.parent)


def found(library, words: str, top_n: int = 10) -> list[str]:
    """Return the PDFs a search of the index finds, as PaperQA's own search gives them to a question."""
    hits = asyncio.run(active_index(library).query(words, top_n=top_n, keep_filenames=True))
    return sorted(name.replace("\\", "/") for _docs, name in hits)


def texts(library) -> set[str]:
    """Return the names of the stored texts, which are the hashes the file list gives."""
    return {path.stem for path in (library.module.get_active_index_dir() / "docs").iterdir()}


def copy_pdf(library, name: str, copy: str) -> None:
    target = library.folder / copy
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(library.folder / name, target)


def lose_text(library, *names: str) -> None:
    for name in names:
        (library.module.get_active_index_dir() / "docs" / f"{library.files()[name]}.zip").unlink()


def leave_entries(library, *names: str) -> None:
    """Add search entries for PDFs the file list doesn't have, as removals did before."""
    write_entries(
        library,
        [("add", {"file_location": name, "body": f"text of {name}", "title": name, "year": "2026"}) for name in names],
    )


def write_entries(library, changes: list[tuple]) -> None:
    """Make these changes to the search index, trying again as a rebuild does when Windows refuses a write (#238)."""
    index = active_index(library, capped_class(library))
    index.unsaved = changes

    async def write():
        # Saving the index empties the file list before it reads it, unless it was read already.
        await index.index_files
        await index.try_write(index.write_unsaved)
        await index.save_index()

    asyncio.run(write())


def ask_to_stop(library) -> None:
    (library.root / "index" / "rebuild.stop").touch()


# Removing PDFs


@pytest.mark.integration
def test_removed_pdfs_leave_the_list_the_stored_text_and_the_search_index(library):
    gone = [f"gone {number}.pdf" for number in range(12)]
    library.add("kept.pdf", *gone)
    library.rebuild()
    library.remove(*gone)

    code, _lines = library.rebuild()

    assert code == 0
    assert list(library.files()) == ["kept.pdf"]
    assert texts(library) == set(library.files().values())
    assert library.searchable() == ["kept.pdf"]
    # With the top result taken by a PDF that is no longer listed, this search would find nothing.
    assert found(library, "text", top_n=1) == ["kept.pdf"]


@pytest.mark.integration
def test_removing_a_copy_keeps_the_text_and_search_entry_of_the_other(library):
    library.add("a.pdf", "b.pdf")
    # Every word of the path removed is also in the path kept, in the same order.
    copy_pdf(library, "a.pdf", "copy/a.pdf")
    library.rebuild()
    library.remove("a.pdf")

    library.rebuild()

    assert sorted(library.files()) == ["b.pdf", "copy/a.pdf"]
    assert texts(library) == set(library.files().values())
    assert library.searchable() == ["b.pdf", "copy/a.pdf"]
    assert found(library, "text") == ["b.pdf", "copy/a.pdf"]


@pytest.mark.integration
def test_removing_every_copy_deletes_the_text_they_shared(library):
    library.add("a.pdf", "b.pdf")
    copy_pdf(library, "a.pdf", "copy/a.pdf")
    library.rebuild()
    library.remove("a.pdf", "copy/a.pdf")

    library.rebuild()

    assert list(library.files()) == ["b.pdf"]
    assert texts(library) == set(library.files().values())
    assert library.searchable() == ["b.pdf"]


@pytest.mark.integration
def test_no_old_path_comes_back_when_every_pdf_has_moved(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    for name in ("a.pdf", "b.pdf"):
        copy_pdf(library, name, f"moved/{name}")
        library.remove(name)

    library.rebuild()

    assert sorted(library.files()) == ["moved/a.pdf", "moved/b.pdf"]
    assert texts(library) == set(library.files().values())
    assert found(library, "text") == ["moved/a.pdf", "moved/b.pdf"]


@pytest.mark.integration
def test_the_list_is_empty_but_readable_when_a_stop_follows_the_removal_of_every_pdf(library):
    library.add("a.pdf")
    library.rebuild()
    library.remove("a.pdf")
    library.add("b.pdf")
    ask_to_stop(library)

    code, lines = library.rebuild()

    assert code == library.module.rebuild_client.STOPPED_EXIT_CODE
    assert "Indexed after run: 0" in lines
    assert library.files() == {}
    assert library.searchable() == []


@pytest.mark.integration
def test_removed_pdfs_leave_the_search_index_when_the_build_then_fails(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    library.remove("a.pdf")
    library.add("c.pdf")

    def fail(name):
        raise RuntimeError("the embedding model is down")

    library.on_read = fail

    code, _lines = library.rebuild()

    assert code == library.module.rebuild_client.FAILED_EXIT_CODE
    assert library.searchable() == ["b.pdf"]


# Repairing an index


@pytest.mark.integration
def test_a_listed_pdf_without_its_text_is_indexed_again(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    lose_text(library, "a.pdf")

    code, lines = library.rebuild()

    assert code == 0
    assert library.estimated == [["a.pdf"]]
    assert library.read == ["a.pdf"]
    assert "1 PDF in the index had lost its stored text and is indexed again if it is still in scope." in lines
    assert "Indexed before run: 1" in lines
    assert "Indexed after run: 2" in lines
    assert texts(library) == set(library.files().values())
    # Once each: indexing it again must not leave its old search entry beside the new one.
    assert library.searchable() == ["a.pdf", "b.pdf"]
    assert found(library, "text") == ["a.pdf", "b.pdf"]


@pytest.mark.integration
def test_a_removed_pdf_that_had_lost_its_text_is_cleared_without_being_read(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    lose_text(library, "a.pdf")
    library.remove("a.pdf")

    library.rebuild()

    assert library.read == []
    assert list(library.files()) == ["b.pdf"]
    assert library.searchable() == ["b.pdf"]


@pytest.mark.integration
def test_every_pdf_can_be_indexed_again_when_all_had_lost_their_text(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    lose_text(library, "a.pdf", "b.pdf")

    _code, lines = library.rebuild()

    assert "2 PDFs in the index had lost their stored text and are indexed again if they are still in scope." in lines
    assert found(library, "text") == ["a.pdf", "b.pdf"]
    assert library.searchable() == ["a.pdf", "b.pdf"]


@pytest.mark.integration
def test_entries_left_by_earlier_removals_are_cleared_though_nothing_else_changes(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    leave_entries(library, "gone.pdf", "old/gone.pdf")
    assert library.searchable() == ["a.pdf", "b.pdf", "gone.pdf", "old/gone.pdf"]

    library.rebuild()

    assert library.read == []
    assert library.searchable() == ["a.pdf", "b.pdf"]
    assert sorted(library.files()) == ["a.pdf", "b.pdf"]
    assert found(library, "text") == ["a.pdf", "b.pdf"]


@pytest.mark.integration
def test_a_pdf_that_comes_back_is_searched_once_after_an_old_entry_was_left_for_it(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    leave_entries(library, "back.pdf")
    library.add("back.pdf")

    library.rebuild()

    assert library.searchable() == ["a.pdf", "b.pdf", "back.pdf"]


@pytest.mark.integration
def test_a_pdf_that_lost_its_text_is_not_counted_as_failed(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    lose_text(library, "a.pdf")
    ask_to_stop(library)

    _code, lines = library.rebuild()

    assert "Failed PDFs: 0" in lines
    assert list(library.files()) == ["b.pdf"]


# Dropping PDFs from the file list


@pytest.mark.unit
def test_nothing_is_cleared_for_missing_text_without_a_file_list(library):
    assert library.module.clear_documents_without_text(library.root / "nowhere") == 0


@pytest.mark.unit
def test_nothing_is_cleared_for_missing_text_from_a_damaged_file_list(library):
    (library.root / "files.zip").write_bytes(b"damaged")

    assert library.module.clear_documents_without_text(library.root) == 0
    assert (library.root / "files.zip").read_bytes() == b"damaged"


@pytest.mark.integration
def test_a_file_list_with_every_text_there_is_not_written_again(library):
    library.add("a.pdf")
    library.rebuild()
    folder = library.module.get_active_index_dir()

    with mock.patch.object(Path, "write_bytes") as write:
        assert library.module.clear_documents_without_text(folder) == 0

    write.assert_not_called()


@pytest.mark.unit
def test_a_failed_pdf_is_left_to_the_retry_of_failed_pdfs(library):
    (library.root / "docs").mkdir()
    write_files_zip(library.root, {"a.pdf": "ERROR", "b.pdf": "lost"})

    assert library.module.clear_documents_without_text(library.root) == 1
    assert pickle.loads(zlib.decompress((library.root / "files.zip").read_bytes())) == {"a.pdf": "ERROR"}


# Choosing the search entries to keep


def entry(location: str, body: str = "text") -> dict:
    return {"file_location": location, "body": body}


@pytest.mark.parametrize(
    ("entries", "listed", "kept"),
    [
        ([], {"a.pdf": "#text"}, []),
        ([entry("a.pdf"), entry("gone.pdf")], {"a.pdf": "#text"}, [entry("a.pdf")]),
        # The list marks a PDF that failed, and whatever the search holds for it is from before that.
        ([entry("a.pdf")], {"a.pdf": "ERROR"}, []),
        # Of several for one PDF, the one whose text the list names is kept, wherever it comes.
        ([entry("a.pdf", "old"), entry("a.pdf")], {"a.pdf": "#text"}, [entry("a.pdf")]),
        ([entry("a.pdf"), entry("a.pdf", "old")], {"a.pdf": "#text"}, [entry("a.pdf")]),
        ([entry("a.pdf"), entry("a.pdf")], {"a.pdf": "#text"}, [entry("a.pdf")]),
        # A listed PDF never loses its only entry, even when the list names another text.
        ([entry("a.pdf", "old")], {"a.pdf": "#text"}, [entry("a.pdf", "old")]),
    ],
)
@pytest.mark.unit
def test_entries_to_keep(library, entries, listed, kept):
    assert library.module.entries_to_keep(entries, listed, lambda body: f"#{body}") == kept


# Clearing the search entries


def capped_class(library):
    from paperqa.agents.search import SearchIndex

    return library.module.lock_capped_index(SearchIndex)


def meta(library) -> str:
    return (library.module.get_active_index_dir() / "index" / "meta.json").read_text(encoding="utf-8")


def clear_leftovers(library, index_class) -> list[str]:
    with mock.patch("builtins.print") as print_mock:
        asyncio.run(library.module.clear_leftover_entries(index_class, library.module.get_active_index_dir()))
    return [call.args[0] for call in print_mock.call_args_list]


@pytest.mark.integration
def test_an_index_with_nothing_left_over_is_not_written(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    before = meta(library)

    assert clear_leftovers(library, capped_class(library)) == []

    assert meta(library) == before


@pytest.mark.unit
def test_clearing_creates_no_index_where_there_is_none(library):
    assert clear_leftovers(library, capped_class(library)) == []

    assert not library.module.get_active_index_dir().exists()


@pytest.mark.integration
def test_clearing_leaves_an_empty_search_index_alone(library):
    library.add("a.pdf")
    library.rebuild()
    write_entries(library, [("clear", None)])
    assert library.searchable() == []
    before = meta(library)

    assert clear_leftovers(library, capped_class(library)) == []

    assert meta(library) == before


@pytest.mark.parametrize("step", ["add_document", "commit"])
@pytest.mark.integration
def test_a_failed_write_while_clearing_is_tried_again(library, monkeypatch, step):
    from test_rebuild import _FailingWriter

    library.add("a.pdf", "b.pdf")
    library.rebuild()
    leave_entries(library, "gone.pdf")
    capped = capped_class(library)
    real_index = capped.index
    failed = []

    class FailingIndex:
        """Passes everything to the real index, but the first writer it makes fails once."""

        def __init__(self, real):
            self.real = real

        def __getattr__(self, name):
            return getattr(self.real, name)

        def writer(self):
            writer = self.real.writer()
            if failed:
                return writer
            failed.append(step)
            return _FailingWriter(writer, step)

    async def index(self):
        return FailingIndex(await real_index.fget(self))

    monkeypatch.setattr(capped, "index", property(index))
    monkeypatch.setattr(library.module, "WRITE_RETRY_PAUSE_SECONDS", 0.05)

    lines = clear_leftovers(library, capped)

    assert failed == [step]
    assert lines[0].startswith("Writing the index failed; trying again (try 2 of 5)")
    assert library.searchable() == ["a.pdf", "b.pdf"]
    assert sorted(library.files()) == ["a.pdf", "b.pdf"]


def hold_index_record(library):
    """Keep the index's meta.json open, so that Windows refuses to replace it. A commit writes the files that mark
    entries as deleted just before it, so it fails with those left behind."""
    return (library.module.get_active_index_dir() / "index" / "meta.json").open()


only_windows = pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to replace an open file")


@only_windows
@pytest.mark.integration
def test_a_clearing_that_failed_part_way_is_tried_again_without_the_files_it_left(library):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    leave_entries(library, "gone.pdf")
    lines = []

    with hold_index_record(library) as held:

        def let_go(line):
            lines.append(line)
            held.close()

        with mock.patch("builtins.print", side_effect=let_go):
            folder = library.module.get_active_index_dir()
            asyncio.run(library.module.clear_leftover_entries(capped_class(library), folder))

    assert lines[0].startswith("Writing the index failed; trying again (try 2 of 5)")
    assert not [line for line in lines if line.startswith("Could not clear")]
    assert library.searchable() == ["a.pdf", "b.pdf"]


@only_windows
@pytest.mark.integration
def test_the_next_rebuild_clears_what_a_clearing_that_kept_failing_left(library, monkeypatch):
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    leave_entries(library, "gone.pdf")

    with hold_index_record(library), monkeypatch.context() as patcher:
        patcher.setattr(library.module, "WRITE_RETRY_PAUSE_SECONDS", 0.05)
        lines = clear_leftovers(library, capped_class(library))

    assert lines[-1].startswith("Could not clear the search entries of removed PDFs")
    assert library.searchable() == ["a.pdf", "b.pdf", "gone.pdf"]

    library.rebuild()

    assert library.searchable() == ["a.pdf", "b.pdf"]


@pytest.mark.integration
def test_a_clearing_that_fails_is_reported_and_keeps_the_index_and_its_lock_free(library, monkeypatch):
    library.add("a.pdf")
    library.rebuild()
    leave_entries(library, "gone.pdf")
    capped = capped_class(library)

    async def fail(self):
        async with self.writer() as writer:
            writer.delete_all_documents()
        raise ValueError("no room on the disk")

    monkeypatch.setattr(capped, "drop_leftover_entries", fail)

    assert clear_leftovers(library, capped) == [
        "Could not clear the search entries of removed PDFs; the next rebuild tries again: no room on the disk"
    ]

    assert library.searchable() == ["a.pdf", "gone.pdf"]
    library.rebuild()
    assert library.searchable() == ["a.pdf"]


# PaperQA's removal


@pytest.mark.integration
def test_removing_a_pdf_the_index_does_not_list_changes_nothing(library):
    library.add("a.pdf")
    library.rebuild()
    index = active_index(library, capped_class(library))

    asyncio.run(index.remove_from_index("unknown.pdf"))

    assert not index.changed
    assert list(library.files()) == ["a.pdf"]


@pytest.mark.integration
def test_the_list_is_saved_before_the_text_is_deleted(library):
    """A question asked meanwhile must not find a listed PDF without its text."""
    library.add("a.pdf", "b.pdf")
    library.rebuild()
    index = active_index(library, capped_class(library))
    seen = []
    real_save = type(index).save_index

    async def save(self):
        await real_save(self)
        seen.append((sorted(library.files()), len(texts(library))))

    with mock.patch.object(type(index), "save_index", save):
        asyncio.run(index.remove_from_index("a.pdf"))

    assert seen == [(["b.pdf"], 2)]
    assert texts(library) == set(library.files().values())


@pytest.mark.unit
def test_paperqa_still_removes_and_searches_the_way_the_fix_relies_on():
    import inspect

    from paperqa.agents import search

    assert "await search_index.remove_from_index(extra_file)" in inspect.getsource(search.get_directory_index)
    removal = inspect.getsource(search.SearchIndex.remove_from_index)
    assert "index_files.pop(file_location)" in removal
    assert 'f"{filehash}.{self.storage.extension()}"' in removal
    assert "await self.index_files" in inspect.getsource(search.SearchIndex.save_index)
