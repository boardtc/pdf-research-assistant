"""Keeping a library's index when its PDF folder moves (#203), with real PaperQA settings and hand-written file lists."""

import json
import os
import pickle
import shutil
import zlib
from pathlib import Path
from unittest import mock

import pytest

from pdf_research_assistant import index_folders, index_record


def _settings(paper_dir, index_root: Path, chunk_chars: int = 5000):
    from paperqa import Settings
    from paperqa.settings import AgentSettings, IndexSettings, ParsingSettings

    return Settings(
        parsing=ParsingSettings(
            multimodal=False, use_doc_details=False, reader_config={"chunk_chars": chunk_chars, "overlap": 250}
        ),
        agent=AgentSettings(index=IndexSettings(paper_directory=paper_dir, index_directory=index_root)),
    )


def _write_index(index_dir: Path, files, status: str = "hash") -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "files.zip").write_bytes(zlib.compress(pickle.dumps(dict.fromkeys(files, status))))


def _pdfs(folder: Path, names) -> Path:
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"%PDF-1.4")
    return folder


NAMES = ["a.pdf", "b.pdf", str(Path("week 1") / "c.pdf")]


@pytest.fixture
def library(tmp_path):
    """A library built before the app kept index_folders.json: an index and the record of it, named after "old"."""
    root = tmp_path / "index"
    old = _pdfs(tmp_path / "old", NAMES)
    settings = _settings(old, root)
    name = settings.get_index_name()
    _write_index(root / name, NAMES)
    record = {"index": name, "values": index_record.describe_index_settings(settings)}
    (root / index_record.RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    return root, old, name


def _find(paper_dir, root: Path, chunk_chars: int = 5000) -> str:
    return index_folders.find_folder(_settings(paper_dir, root, chunk_chars), index_record.load(root / "any"))


def _kept(root: Path) -> dict:
    return json.loads((root / index_folders.FOLDERS_FILE).read_text(encoding="utf-8"))


# full_path


def test_full_path_is_the_path_paperqa_puts_in_the_index_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert index_folders.full_path(tmp_path / "papers") == str(tmp_path / "papers")
    assert index_folders.full_path("papers") == str(Path("papers").absolute())


@pytest.mark.parametrize("folder", ["C:\\papers", "/home/me/papers"])
def test_full_path_keeps_a_full_path_from_any_kind_of_computer(folder):
    assert index_folders.full_path(folder) == folder


# load and remember


@pytest.mark.parametrize("content", [None, "not json", "[1]"])
def test_load_gives_nothing_when_no_usable_file_is_kept(tmp_path, content):
    if content is not None:
        (tmp_path / index_folders.FOLDERS_FILE).write_text(content, encoding="utf-8")

    assert index_folders.load(tmp_path) == {}


def test_load_skips_unusable_entries(tmp_path):
    (tmp_path / index_folders.FOLDERS_FILE).write_text('{"a": "b", "c": 3, "d": ""}', encoding="utf-8")

    assert index_folders.load(tmp_path) == {"a": "b"}


def test_remember_adds_to_what_is_kept_and_leaves_no_other_file(tmp_path):
    index_folders.remember(tmp_path, "a", "a")
    index_folders.remember(tmp_path, "b", "a")

    assert _kept(tmp_path) == {"a": "a", "b": "a"}
    assert [path.name for path in tmp_path.iterdir()] == [index_folders.FOLDERS_FILE]


def test_remember_gives_up_quietly_and_keeps_the_old_file_when_it_cannot_be_replaced(tmp_path):
    index_folders.remember(tmp_path, "a", "a")

    with mock.patch.object(os, "replace", side_effect=PermissionError("in use")):
        index_folders.remember(tmp_path, "b", "a")

    assert _kept(tmp_path) == {"a": "a"}
    assert [path.name for path in tmp_path.iterdir()] == [index_folders.FOLDERS_FILE]


def test_remember_gives_up_quietly_without_an_index_folder(tmp_path):
    index_folders.remember(tmp_path / "none", "a", "a")

    assert not (tmp_path / "none").exists()


# index_name and active_name


def test_index_name_is_the_name_paperqa_gave_the_index_in_its_old_folder(tmp_path):
    before, after = _settings(tmp_path / "old", tmp_path), _settings(tmp_path / "new", tmp_path)

    assert index_folders.index_name(after, str(tmp_path / "old")) == before.get_index_name()
    assert after.agent.index.paper_directory == tmp_path / "new"


def test_active_name_is_the_name_given_or_else_paperqas_own(tmp_path):
    settings = _settings(tmp_path, tmp_path)
    assert index_folders.active_name(settings) == settings.get_index_name()

    settings.agent.index.name = "given"

    assert index_folders.active_name(settings) == "given"


# indexed_files


def test_indexed_files_leaves_out_failed_pdfs(tmp_path):
    (tmp_path / "files.zip").write_bytes(zlib.compress(pickle.dumps({"a.pdf": "hash", "b.pdf": "ERROR"})))

    assert index_folders.indexed_files(tmp_path) == ["a.pdf"]


def test_indexed_files_is_empty_for_a_missing_or_damaged_index(tmp_path):
    assert index_folders.indexed_files(tmp_path) == []
    (tmp_path / "files.zip").write_bytes(b"damaged")
    assert index_folders.indexed_files(tmp_path) == []


def test_the_failed_mark_is_the_one_paperqa_writes():
    from paperqa.agents.search import FAILED_DOCUMENT_ADD_ID

    assert index_folders.FAILED == FAILED_DOCUMENT_ADD_ID


# share_in_folder


@pytest.mark.parametrize(
    ("there", "share"),
    [(["a.pdf", "b.pdf", "c.pdf", "d.pdf"], 1), (["a.pdf", "b.pdf", "c.pdf"], 0.75), (["a.pdf", "b.pdf"], 0), ([], 0)],
)
def test_share_in_folder_counts_only_above_half(tmp_path, there, share):
    _pdfs(tmp_path, there)

    assert index_folders.share_in_folder(["a.pdf", "b.pdf", "c.pdf", "d.pdf"], tmp_path) == share


def test_share_in_folder_is_0_for_an_empty_index(tmp_path):
    assert index_folders.share_in_folder([], tmp_path) == 0


def test_share_in_folder_stops_once_half_are_missing(tmp_path):
    with mock.patch.object(os.path, "isfile", return_value=False) as isfile:
        assert index_folders.share_in_folder([f"{number}.pdf" for number in range(100)], tmp_path) == 0

    assert isfile.call_count == 50


def test_share_in_folder_ignores_full_paths_and_paths_written_for_another_kind_of_computer(tmp_path):
    _pdfs(tmp_path, ["week/a.pdf"])
    other_separator = "week/a.pdf" if os.sep == "\\" else "week\\a.pdf"

    assert index_folders.share_in_folder([str(tmp_path / "week" / "a.pdf")], tmp_path) == 0
    assert index_folders.share_in_folder([other_separator], tmp_path) == 0


# recorded_folder


@pytest.mark.parametrize("record", [None, {}, {"values": {}}, {"values": {"paper_directory": 3}}])
def test_recorded_folder_is_none_when_the_record_does_not_say(record):
    assert index_folders.recorded_folder(record) == (None, None)


def test_recorded_folder_gives_the_folder_and_what_its_index_is_named_after():
    values = {"paper_directory": "C:\\new"}

    assert index_folders.recorded_folder({"values": values}) == ("C:\\new", "C:\\new")
    assert index_folders.recorded_folder({"values": values, "named_after": 3}) == ("C:\\new", "C:\\new")
    assert index_folders.recorded_folder({"values": values, "named_after": "C:\\old"}) == ("C:\\new", "C:\\old")


# find_folder


def test_a_new_library_is_named_after_its_own_folder_and_nothing_is_written(tmp_path):
    papers = _pdfs(tmp_path / "papers", NAMES)

    assert _find(papers, tmp_path / "index") == str(papers)
    assert not (tmp_path / "index").exists()


def test_an_index_from_before_the_upgrade_keeps_its_name_and_its_folder_is_kept(library):
    root, old, name = library

    assert _find(old, root) == str(old)
    assert index_folders.index_name(_settings(old, root), str(old)) == name
    assert _kept(root) == {str(old): str(old)}


def test_an_index_without_a_record_is_recognised_by_its_own_name(library):
    root, old, _name = library
    (root / index_record.RECORD_NAME).unlink()

    assert _find(old, root) == str(old)
    assert _kept(root) == {str(old): str(old)}


@pytest.mark.parametrize("opened_before_the_move", [True, False])
def test_a_moved_folder_keeps_the_index(library, opened_before_the_move):
    root, old, _name = library
    if opened_before_the_move:
        _find(old, root)
    new = old.rename(old.parent / "new")

    assert _find(new, root) == str(old)
    assert _kept(root)[str(new)] == str(old)


def test_a_second_move_still_finds_the_first_folders_index(library):
    root, old, _name = library
    _find(old.rename(old.parent / "new"), root)
    newer = (old.parent / "new").rename(old.parent / "newer")

    assert _find(newer, root) == str(old)


def test_a_settled_folder_is_not_looked_at_again(library):
    root, old, _name = library
    new = old.rename(old.parent / "new")
    _find(new, root)
    shutil.rmtree(new)

    with mock.patch.object(os.path, "isfile") as isfile:
        assert _find(new, root) == str(old)

    isfile.assert_not_called()


def test_every_index_of_a_moved_folder_is_found_whichever_settings_are_in_use_at_the_time(library):
    root, old, _name = library
    other = _settings(old, root, chunk_chars=3000).get_index_name()
    _write_index(root / other, NAMES)
    new = old.rename(old.parent / "new")

    # No index was ever built with these settings, so the last built one is compared instead.
    assert _find(new, root, chunk_chars=9000) == str(old)
    assert index_folders.index_name(_settings(new, root, chunk_chars=3000), str(old)) == other


def test_a_different_set_of_pdfs_gets_its_own_index_and_stays_open_until_that_is_built(library):
    root, _old, _name = library
    different = _pdfs(_old.parent / "different", ["x.pdf", "y.pdf"])

    assert _find(different, root) == str(different)
    assert not (root / index_folders.FOLDERS_FILE).exists()

    _write_index(root / _settings(different, root).get_index_name(), ["x.pdf"])
    assert _find(different, root) == str(different)
    assert _kept(root) == {str(different): str(different)}


def test_a_synced_folder_that_is_still_filling_up_is_recognised_once_most_pdfs_are_there(library):
    root, old, _name = library
    new = _pdfs(old.parent / "new", ["a.pdf"])
    assert _find(new, root) == str(new)

    _pdfs(new, NAMES)

    assert _find(new, root) == str(old)


def test_a_folder_that_cannot_be_reached_is_not_settled(library):
    root, old, _name = library

    assert _find(old.parent / "unplugged", root) == str(old.parent / "unplugged")
    assert not (root / index_folders.FOLDERS_FILE).exists()


def test_an_index_already_rebuilt_in_the_new_folder_is_the_one_used(library):
    root, old, _name = library
    new = old.rename(old.parent / "new")
    _write_index(root / _settings(new, root).get_index_name(), NAMES)

    assert _find(new, root) == str(new)


def test_the_folder_with_most_of_its_pdfs_here_wins(library):
    root, old, _name = library
    _find(old, root)
    second = _pdfs(old.parent / "second", [*NAMES, "d.pdf"])
    settings = _settings(second, root)
    _write_index(root / settings.get_index_name(), [*NAMES, "d.pdf"])
    _find(second, root)
    index_record.remember(settings, root / settings.get_index_name())

    # Every PDF of the first, but only three of the second's four.
    assert _find(old.rename(old.parent / "new"), root) == str(old)
    # Every PDF of both, so the last built one is used.
    assert _find(second.rename(old.parent / "newer"), root) == str(second)


def test_the_same_index_is_found_each_time_when_the_answer_cannot_be_written(library):
    root, old, _name = library
    new = old.rename(old.parent / "new")

    with mock.patch.object(os, "replace", side_effect=PermissionError("in use")):
        assert _find(new, root) == str(old)
        # The page then records the index under the new folder.
        settings = _settings(new, root)
        index_record.remember(settings, root / index_folders.index_name(settings, str(old)))
        assert _find(new, root) == str(old)

    assert not (root / index_folders.FOLDERS_FILE).exists()
