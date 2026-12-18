import hashlib
import os
import threading
from pathlib import Path

import pytest

from pdf_research_assistant import identical_pdfs, rebuild_estimate
from pdf_research_assistant.identical_pdfs import Comparison, IdenticalGroup, IdenticalPdfs

pytestmark = pytest.mark.unit


def _pdf(folder: Path, name: str, content: bytes) -> str:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return name


def _hashes(tmp_path: Path) -> rebuild_estimate.PdfHashes:
    return rebuild_estimate.PdfHashes.load(tmp_path / "index" / rebuild_estimate.PDF_HASHES_NAME, tmp_path / "papers")


def _compare(tmp_path, files, to_index=(), hashes=None, read=None) -> IdenticalPdfs:
    """Compare these PDFs to the end, in this thread."""
    comparison = Comparison(
        tmp_path / "papers", files, to_index, hashes or _hashes(tmp_path), read=read or identical_pdfs.hash_file
    )
    comparison.run()
    return comparison.result()


def _recorder(reads: list[str], errors: dict | None = None):
    """Read PDFs as usual, keeping the name of each, and raising the error given for a name."""

    def read(path):
        reads.append(Path(path).name)
        if errors and Path(path).name in errors:
            raise errors[Path(path).name]
        return identical_pdfs.hash_file(path)

    return read


# Finding the copies


def test_hash_file_is_the_sha_256_of_the_whole_file(tmp_path):
    _pdf(tmp_path, "a.pdf", b"x" * 700_000)

    assert identical_pdfs.hash_file(tmp_path / "a.pdf") == hashlib.sha256(b"x" * 700_000).hexdigest()


def test_no_copies_means_no_groups_and_no_pdf_is_read(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"one"), _pdf(papers, "b.pdf", b"three")]
    reads = []

    result = _compare(tmp_path, files, files, read=_recorder(reads))

    assert result == IdenticalPdfs()
    assert reads == []


def test_copies_in_several_subfolders_make_one_group(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, name, b"same") for name in ("a.pdf", "week 1/_b.pdf", "week 2/deep/c.pdf")]
    files.append(_pdf(papers, "other.pdf", b"different"))

    result = _compare(tmp_path, files, files)

    assert result.groups == (IdenticalGroup(indexed=(), to_index=("a.pdf", "week 1/_b.pdf", "week 2/deep/c.pdf")),)
    assert (result.copies, result.paid, result.left, result.unreadable) == (2, 2, 0, 0)


def test_different_pdfs_of_the_same_size_are_not_copies(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"one"), _pdf(papers, "b.pdf", b"two")]

    assert _compare(tmp_path, files, files) == IdenticalPdfs()


def test_a_new_copy_of_an_indexed_pdf_is_told_apart_from_the_indexed_one(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "old.pdf", b"same"), _pdf(papers, "new.pdf", b"same")]

    result = _compare(tmp_path, files, ["new.pdf"])

    assert result.groups == (IdenticalGroup(indexed=("old.pdf",), to_index=("new.pdf",)),)
    assert (result.copies, result.paid) == (1, 1)


def test_groups_the_rebuild_pays_for_come_first(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, name, b"aa") for name in ("a1.pdf", "a2.pdf")]
    files += [_pdf(papers, name, b"bbb") for name in ("b1.pdf", "b2.pdf")]

    result = _compare(tmp_path, files, ["b2.pdf"])

    assert [group.indexed for group in result.groups] == [("b1.pdf",), ("a1.pdf", "a2.pdf")]


@pytest.mark.parametrize(
    "indexed, to_index, copies, paid",
    [((), ("a", "b", "c"), 2, 2), (("a",), ("b", "c"), 2, 2), (("a", "b"), ("c",), 2, 1), (("a", "b"), (), 1, 0)],
)
def test_one_pdf_of_each_group_is_not_counted_as_a_copy(indexed, to_index, copies, paid):
    group = IdenticalGroup(indexed, to_index)

    assert (group.copies, group.paid) == (copies, paid)


def test_empty_files_are_left_out_as_paperqa_cannot_index_them(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b""), _pdf(papers, "b.pdf", b"")]

    assert _compare(tmp_path, files, files) == IdenticalPdfs()


# Reading as little as possible


def test_the_second_comparison_reads_nothing_again(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"same"), _pdf(papers, "b.pdf", b"same")]
    first = _compare(tmp_path, files, files)
    reads = []

    assert _compare(tmp_path, files, files, read=_recorder(reads)) == first
    assert reads == []


def test_only_a_changed_pdf_is_read_again(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"same"), _pdf(papers, "b.pdf", b"same")]
    _compare(tmp_path, files, files)
    _pdf(papers, "b.pdf", b"diff")
    os.utime(papers / "b.pdf", (1, 1))
    reads = []

    assert _compare(tmp_path, files, files, read=_recorder(reads)) == IdenticalPdfs()
    assert reads == ["b.pdf"]


def test_pdfs_that_could_match_one_to_index_are_read_first_then_the_smallest(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, name, b"a") for name in ("a1.pdf", "a2.pdf")]
    files += [_pdf(papers, name, b"bb") for name in ("b1.pdf", "b2.pdf")]
    files += [_pdf(papers, name, b"ccc") for name in ("c1.pdf", "c2.pdf")]
    reads = []

    _compare(tmp_path, files, ["c2.pdf"], read=_recorder(reads))

    assert reads == ["c1.pdf", "c2.pdf", "a1.pdf", "a2.pdf", "b1.pdf", "b2.pdf"]


# PDFs that cannot be read or disappear


def test_a_pdf_that_cannot_be_read_is_counted_and_the_others_still_compared(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, name, b"same") for name in ("a.pdf", "b.pdf", "c.pdf")]

    result = _compare(tmp_path, files, files, read=_recorder([], {"b.pdf": PermissionError("locked")}))

    assert result.groups == (IdenticalGroup((), ("a.pdf", "c.pdf")),)
    assert (result.unreadable, result.left) == (1, 0)


def test_a_pdf_that_disappears_while_being_compared_is_left_out(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"same"), _pdf(papers, "b.pdf", b"same")]

    result = _compare(tmp_path, files, files, read=_recorder([], {"b.pdf": FileNotFoundError("gone")}))

    assert result == IdenticalPdfs()


def test_a_pdf_gone_before_its_size_is_read_is_left_out(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"same"), "gone.pdf"]

    assert _compare(tmp_path, files, files) == IdenticalPdfs()


def test_a_pdf_whose_size_cannot_be_read_is_counted(tmp_path, monkeypatch):
    papers = tmp_path / "papers"
    files = [_pdf(papers, "a.pdf", b"same")]
    hashes = _hashes(tmp_path)
    monkeypatch.setattr(hashes, "stat", lambda path: (_ for _ in ()).throw(PermissionError("no")))

    assert _compare(tmp_path, files, files, hashes=hashes) == IdenticalPdfs(unreadable=1)


# Running out of time


def test_the_pdfs_not_read_in_time_are_counted_and_then_finished_for_next_time(tmp_path):
    papers = tmp_path / "papers"
    files = [_pdf(papers, name, b"same") for name in ("a.pdf", "b.pdf", "c.pdf")]
    reading_last, carry_on = threading.Event(), threading.Event()

    def slow(path):
        if Path(path).name == "c.pdf":
            reading_last.set()
            assert carry_on.wait(20)
        return identical_pdfs.hash_file(path)

    comparison = Comparison(papers, files, files, _hashes(tmp_path), read=slow).start()
    assert reading_last.wait(20)
    result = comparison.result(wait=0.01)
    carry_on.set()

    assert result.groups == (IdenticalGroup((), ("a.pdf", "b.pdf")),)
    assert result.left == 1
    assert comparison.result(wait=20).left == 0
    reads = []
    assert _compare(tmp_path, files, files, read=_recorder(reads)).copies == 2
    assert reads == []


def test_when_not_even_the_sizes_were_read_in_time_nothing_is_known(tmp_path):
    assert Comparison(tmp_path, ["a.pdf"], [], _hashes(tmp_path)).result() == IdenticalPdfs(left=None)


# Wording


def _result(*groups, **changes) -> IdenticalPdfs:
    return IdenticalPdfs(groups=tuple(IdenticalGroup(*group) for group in groups), **changes)


@pytest.mark.parametrize("paper_list", [True, False])
def test_without_copies_there_is_no_warning(paper_list):
    assert identical_pdfs.describe_copies(IdenticalPdfs(), paper_list) is None
    assert identical_pdfs.describe_not_compared(IdenticalPdfs()) is None
    assert identical_pdfs.describe(IdenticalPdfs(), paper_list) == []


def test_one_copy_the_rebuild_would_pay_for():
    text = identical_pdfs.describe_copies(_result((("a.pdf",), ("b.pdf",))), paper_list=False)

    assert text.startswith(
        "1 PDF is an identical copy of another PDF in this library. PaperQA indexes every copy, so this rebuild "
        "would pay for 1 copy you don't need."
    )


def test_several_copies_some_of_them_paid_for():
    text = identical_pdfs.describe_copies(
        _result((("a.pdf",), ("b.pdf", "c.pdf")), (("d.pdf", "e.pdf"), ())), paper_list=False
    )

    assert text.startswith("3 PDFs are identical copies of other PDFs in this library.")
    assert "would pay for 2 copies you don't need" in text


def test_copies_all_in_the_index_already_are_not_paid_for():
    text = identical_pdfs.describe_copies(_result((("a.pdf", "b.pdf"), ())), paper_list=False)

    assert "Every copy is already in the index, so this rebuild doesn't pay for any of them." in text
    assert "would pay" not in text


def test_the_advice_fits_whether_a_paper_list_is_in_use():
    result = _result((("a.pdf",), ("b.pdf",)))

    with_list = identical_pdfs.describe_copies(result, paper_list=True)
    without = identical_pdfs.describe_copies(result, paper_list=False)

    assert identical_pdfs.PAPER_LIST_ADVICE in with_list and identical_pdfs.FOLDER_ADVICE not in with_list
    assert identical_pdfs.FOLDER_ADVICE in without and identical_pdfs.PAPER_LIST_ADVICE not in without
    for text in (with_list, without):
        assert identical_pdfs.NEVER_MOVED_NOTE in text


@pytest.mark.parametrize(
    "groups, keep_indexed, left_out",
    [
        ([((), ("a", "b"))], False, False),
        ([(("a", "b"), ())], False, True),
        ([(("a",), ("b",))], True, True),
        ([((), ("a", "b")), (("c", "d"), ())], False, True),
    ],
)
def test_indexed_copies_are_advised_on_only_when_there_are_some(groups, keep_indexed, left_out):
    text = identical_pdfs.describe_copies(_result(*groups), paper_list=True)

    assert (identical_pdfs.KEEP_INDEXED_NOTE in text) is keep_indexed
    assert (identical_pdfs.INDEXED_LEFT_OUT_NOTE in text) is left_out


@pytest.mark.parametrize(
    "changes, words",
    [
        ({"left": None}, "The PDFs were not checked for identical copies, because listing them took too long"),
        ({"left": 1}, "Not every PDF was compared: 1 PDF the same size as another was not read in time"),
        ({"left": 3}, "Not every PDF was compared: 3 PDFs the same size as another were not read in time"),
        ({"unreadable": 1}, "Not every PDF was compared: 1 PDF could not be read"),
        ({"unreadable": 2}, "Not every PDF was compared: 2 PDFs could not be read"),
        ({"left": 1, "unreadable": 2}, "was not read in time, and 2 PDFs could not be read"),
    ],
)
def test_pdfs_not_compared_are_said_so(changes, words):
    text = identical_pdfs.describe_not_compared(IdenticalPdfs(**changes))

    assert words in text
    # Only time running out is put right by trying again later.
    assert ("next estimate" in text) is ("left" in changes)
    assert identical_pdfs.describe(IdenticalPdfs(**changes), paper_list=True) == [f"- {text}"]


def test_paths_are_written_as_this_computer_writes_them():
    assert identical_pdfs.shown_paths(("week 1/_a.pdf", "b.pdf")) == [str(Path("week 1/_a.pdf")), "b.pdf"]


def test_the_terminal_lines_list_each_group_with_its_paths():
    result = _result((("a/_x.pdf",), ("b/_x.pdf",)), (("c.pdf", "d.pdf"), ()), left=2)

    lines = identical_pdfs.describe(result, paper_list=True)

    assert lines[0] == f"- {identical_pdfs.describe_copies(result, paper_list=True)}"
    assert lines[1:-1] == [
        "  Identical PDFs 1 of 2:",
        f"    To be indexed by this rebuild: {Path('b/_x.pdf')}",
        f"    Already in the index: {Path('a/_x.pdf')}",
        "  Identical PDFs 2 of 2:",
        "    Already in the index: c.pdf",
        "    Already in the index: d.pdf",
    ]
    assert lines[-1] == f"- {identical_pdfs.describe_not_compared(result)}"
