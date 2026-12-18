import json
import math
import os
import threading
from dataclasses import replace
from pathlib import Path

import litellm
import pytest
import tiktoken
from paperqa import Settings
from paperqa.settings import MultimodalOptions

from pdf_research_assistant import estimate, rebuild_estimate
from pdf_research_assistant.rebuild_estimate import PdfReading

pytestmark = pytest.mark.unit

TINY_PDF = Path(__file__).parent / "fixtures" / "tiny-enthusiasm.pdf"
EMBEDDING = "text-embedding-3-small"
MODEL = "gpt-4o-mini"


def _settings(
    media=False, whole_page=False, concurrency=1, radius=1, embedding=EMBEDDING, llm=MODEL, doc_details=True
) -> Settings:
    """Real PaperQA settings with the app's chunk size and picture resolution."""
    settings = Settings(llm=llm, summary_llm=llm, embedding=embedding)
    settings.parsing.use_doc_details = doc_details
    settings.parsing.multimodal = media
    settings.parsing.reader_config = {"chunk_chars": 5000, "overlap": 250, "dpi": 150, "full_page": whole_page}
    settings.parsing.enrichment_page_radius = radius
    settings.agent.index.concurrency = concurrency
    return settings


def _reading(pages=10, characters=30000, seconds=0.5, open_seconds=0.0, tokens=None) -> PdfReading:
    """A PDF whose text was read: seconds is how long all its pages take."""
    return PdfReading(
        pages=pages,
        open_seconds=open_seconds,
        characters=characters,
        seconds_per_page=seconds / pages if pages else 0,
        tokens=tokens,
    )


def _estimate(**changes) -> rebuild_estimate.RebuildEstimate:
    values = dict(
        pdfs=2,
        read=2,
        pages=20,
        embedding_model=EMBEDDING,
        embedding_tokens=15000,
        embedding_cost=0.0003,
        citation_pdfs=0,
        citation_model=MODEL,
        citation_calls=2,
        citation_cost=0.0,
        enrichment_model=None,
        pictures=0,
        enrichment_cost=0.0,
        seconds=40.0,
        whole_page=False,
        local=False,
    )
    return rebuild_estimate.RebuildEstimate(**(values | changes))


# pages_to_read


def test_pages_to_read_reads_the_middle_page_of_a_pdf():
    # One page from each of many PDFs gives the text per page more closely than a few pages from fewer PDFs.
    assert rebuild_estimate.pages_to_read(100) == [50]
    assert rebuild_estimate.pages_to_read(1) == [0]


def test_pages_to_read_reads_every_page_of_a_short_pdf():
    assert rebuild_estimate.pages_to_read(2, count=3) == [0, 1]


def test_pages_to_read_spreads_a_few_pages_through_a_long_pdf():
    assert rebuild_estimate.pages_to_read(100, count=3) == [25, 50, 75]


def test_pages_to_read_reads_nothing_of_a_pdf_without_pages():
    assert rebuild_estimate.pages_to_read(0) == []


# Reading the PDFs


class _Page:
    def __init__(self, text="x" * 1000, error=None):
        self.text, self.error = text, error

    def extract_text(self):
        if self.error:
            raise self.error
        return self.text


class _Reader:
    def __init__(self, pages):
        self.pages = pages


class _CountedReader:
    """A reader whose PDF records its page count, and whose pages would take time to list."""

    def __init__(self, count):
        self.trailer = {"/Root": {"/Pages": {"/Count": count}}}

    @property
    def pages(self):
        raise AssertionError("listed the pages")


def _ticks(*values):
    """A clock that gives these times, then the last one for ever."""
    values = list(values)
    return lambda: values.pop(0) if len(values) > 1 else values[0]


def test_open_and_count_counts_the_pages_of_a_real_pdf():
    reader, reading = rebuild_estimate.open_and_count(TINY_PDF)

    assert reading.pages == 1
    assert reading.open_seconds > 0
    assert reading.text_read is False
    assert len(reader.pages) == 1


def test_count_pages_reads_the_page_count_the_pdf_records():
    assert rebuild_estimate.count_pages(_CountedReader(7)) == 7


def test_count_pages_lists_the_pages_when_the_pdf_records_no_count():
    assert rebuild_estimate.count_pages(_Reader([_Page()] * 3)) == 3


def test_open_and_count_counts_a_pdf_that_cannot_be_opened_as_empty(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_text("not a pdf", encoding="utf-8")

    reader, reading = rebuild_estimate.open_and_count(broken)

    assert reader is None
    assert reading.pages == 0


def test_read_text_reads_a_real_pdfs_text():
    reader, reading = rebuild_estimate.open_and_count(TINY_PDF)

    reading = rebuild_estimate.read_text(reader, reading)

    # The fixture's five lines, as pypdf reads them.
    assert 150 < reading.characters < 200
    assert reading.seconds_per_page > 0
    assert reading.text_read is True


def test_read_text_scales_the_pages_it_read_to_the_whole_pdf():
    reading = rebuild_estimate.read_text(_Reader([_Page()] * 30), PdfReading(pages=30, open_seconds=0.1))

    assert reading.characters == 30000
    # Without a tokenizer, four characters make a token.
    assert reading.tokens == 30000 // estimate.CHARACTERS_PER_TOKEN


def test_read_text_counts_listing_the_pages_as_opening_the_pdf_not_reading_its_pages():
    # Listing a long PDF's pages takes a while once, the first time; it must not be charged to every page.
    reading = rebuild_estimate.read_text(
        _Reader([_Page()] * 100), PdfReading(pages=100, open_seconds=0.1), clock=_ticks(0, 5, 6)
    )

    assert reading.open_seconds == pytest.approx(5.1)
    assert reading.seconds_per_page == pytest.approx(1)


def test_read_text_reads_nothing_from_a_pdf_whose_pages_cannot_be_listed():
    reading = rebuild_estimate.read_text(_CountedReader(4), PdfReading(pages=4, open_seconds=0.1))

    assert (reading.characters, reading.tokens) == (0, 0)


def test_read_text_counts_tokens_with_the_tokenizer_given():
    reading = rebuild_estimate.read_text(
        _Reader([_Page("one two")] * 10), PdfReading(pages=10, open_seconds=0.1), count_tokens=lambda text: 2
    )

    assert reading.tokens == 20


def test_read_text_counts_a_page_whose_text_cannot_be_read_as_empty():
    reading = rebuild_estimate.read_text(_Reader([_Page(error=ValueError("bad font"))]), PdfReading(1, 0.1))

    assert reading.characters == 0
    assert reading.tokens == 0


# token_counter


def test_token_counter_uses_the_embedding_models_own_tokenizer():
    words = "Teacher enthusiasm and student motivation"
    expected = len(tiktoken.encoding_for_model(EMBEDDING).encode(words))

    assert rebuild_estimate.token_counter(EMBEDDING)(words) == expected
    # LiteLLM's provider prefix makes no difference.
    assert rebuild_estimate.token_counter(f"openai/{EMBEDDING}")(words) == expected


def test_token_counter_falls_back_to_openais_usual_tokenizer_for_other_models():
    words = "Teacher enthusiasm and student motivation"

    assert rebuild_estimate.token_counter("ollama/nomic-embed-text")(words) == len(
        tiktoken.get_encoding(rebuild_estimate.FALLBACK_ENCODING).encode(words)
    )


def test_token_counter_counts_text_that_looks_like_a_special_token():
    assert rebuild_estimate.token_counter(EMBEDDING)("<|endoftext|>") > 1


def test_a_pdf_without_pages_has_no_text_to_read():
    assert PdfReading(pages=0, open_seconds=0.1, characters=0).text_read is False


# read_sample


def test_read_sample_counts_and_reads_every_pdf_when_there_is_time():
    readings = []

    rebuild_estimate.read_sample(
        [Path(f"{n}.pdf") for n in range(5)], readings, open_pdf=lambda path: _Reader([_Page()] * 4)
    )

    assert len(readings) == 5
    assert all(reading.text_read for reading in readings)


def test_read_sample_counts_pages_first_then_reads_text_while_there_is_time():
    # Each look at the clock takes a second. Counting stops at 60% of the 12 seconds, after three PDFs; reading
    # text stops when all 12 have gone, after one.
    clock = _ticks(*range(100))
    readings = []

    rebuild_estimate.read_sample(
        [Path(f"{n}.pdf") for n in range(9)],
        readings,
        seconds=12,
        clock=clock,
        open_pdf=lambda path: _Reader([_Page()] * 2),
        order=list,
    )

    assert [reading.pages for reading in readings] == [2, 2, 2]
    assert [reading.text_read for reading in readings] == [True, False, False]


def test_read_sample_counts_tokens_with_the_tokenizer_given():
    readings = []

    rebuild_estimate.read_sample(
        [Path("a.pdf")], readings, open_pdf=lambda path: _Reader([_Page()] * 4), count_tokens=lambda text: 5
    )

    assert readings[0].tokens == 20


def test_read_sample_counts_and_reads_at_least_one_pdf():
    readings = []

    rebuild_estimate.read_sample(
        [Path("a.pdf"), Path("b.pdf")],
        readings,
        seconds=1,
        clock=_ticks(0, 5),
        open_pdf=lambda path: _Reader([_Page()]),
    )

    assert len(readings) == 1
    assert readings[0].text_read is True


def test_read_sample_reads_no_text_from_a_pdf_that_could_not_be_opened():
    def open_pdf(path):
        raise ValueError("not a pdf")

    readings = []

    rebuild_estimate.read_sample([Path("bad.pdf")], readings, open_pdf=open_pdf)

    assert readings == [PdfReading(pages=0, open_seconds=readings[0].open_seconds)]


def test_read_sample_reads_pdfs_from_across_the_library_not_just_the_first_ones():
    paths = [Path(f"{n:03}.pdf") for n in range(100)]

    def sample():
        opened = []
        rebuild_estimate.read_sample(
            paths, [], seconds=5, clock=_ticks(*range(100)), open_pdf=lambda path: opened.append(path) or _Reader([])
        )
        return opened

    first = sample()
    assert first != paths[: len(first)]
    # The same PDFs each time, so the estimate does not change from one page load to the next.
    assert sample() == first


def test_read_sample_in_time_returns_what_was_read_when_a_pdf_takes_too_long():
    release = threading.Event()

    def open_pdf(path):
        if path.name == "slow.pdf":
            release.wait(5)
        return _Reader([_Page()])

    paths = [Path("a.pdf"), Path("slow.pdf"), Path("b.pdf")]
    try:
        readings = rebuild_estimate.read_sample_in_time(paths, seconds=5, wait=0.3, open_pdf=open_pdf, order=list)
    finally:
        release.set()

    assert [reading.pages for reading in readings] == [1]


def test_read_sample_in_time_returns_every_reading_when_all_finish():
    readings = rebuild_estimate.read_sample_in_time([TINY_PDF, TINY_PDF])

    assert [reading.pages for reading in readings] == [1, 1]
    assert all(reading.text_read for reading in readings)


def test_read_sample_in_time_counts_tokens_with_the_tokenizer_given():
    readings = rebuild_estimate.read_sample_in_time([TINY_PDF], count_tokens=lambda text: 3)

    assert readings[0].tokens == 3


def test_read_sample_in_time_uses_the_kept_page_counts_given(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(tmp_path / "counts.json", tmp_path)
    counts.put(pdf, 7)

    readings = rebuild_estimate.read_sample_in_time(
        [pdf, pdf], seconds=0, counts=counts, open_pdf=lambda path: _Reader([_Page()])
    )

    # With no time to spare, one PDF is opened to read its text; the other keeps its count unopened.
    assert sorted(reading.pages for reading in readings) == [1, 7]


# Kept page counts


def _pdf(folder: Path, name: str, content: bytes = b"%PDF-1.4 x") -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_page_counts_keep_a_count_for_an_unchanged_pdf_across_estimates(tmp_path):
    pdf = _pdf(tmp_path / "papers", "sub/a.pdf")
    file = tmp_path / "index" / rebuild_estimate.PAGE_COUNTS_NAME
    counts = rebuild_estimate.PageCounts.load(file, tmp_path / "papers")
    counts.put(pdf, 12)
    counts.save()

    assert rebuild_estimate.PageCounts.load(file, tmp_path / "papers").get(pdf) == 12
    # Kept by the path under the PDF folder, with the PDF's size and modification time.
    entry = json.loads(file.read_text(encoding="utf-8"))["sub/a.pdf"]
    assert entry == {"pages": 12, "size": pdf.stat().st_size, "mtime_ns": pdf.stat().st_mtime_ns}


def _next_estimate(counts):
    """The same counts as the next estimate finds them, listing the folders afresh."""
    return rebuild_estimate.PageCounts(None, counts.paper_dir, counts.entries)


def test_page_counts_count_a_pdf_again_once_its_size_changes(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 12)
    stat = pdf.stat()
    pdf.write_bytes(b"%PDF-1.4 longer")
    os.utime(pdf, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert _next_estimate(counts).get(pdf) is None


def test_page_counts_count_a_pdf_again_once_it_is_modified(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 12)
    stat = pdf.stat()
    os.utime(pdf, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    assert _next_estimate(counts).get(pdf) is None


def test_page_counts_have_no_count_for_a_pdf_never_counted(tmp_path):
    assert rebuild_estimate.PageCounts(None, tmp_path).get(_pdf(tmp_path, "a.pdf")) is None


def test_page_counts_have_no_count_for_a_missing_pdf(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 12)
    pdf.unlink()

    assert _next_estimate(counts).get(pdf) is None


def test_page_counts_list_each_folder_once_rather_than_asking_pdf_by_pdf(monkeypatch, tmp_path):
    paths = [_pdf(tmp_path / "a", "1.pdf"), _pdf(tmp_path / "a", "2.pdf"), _pdf(tmp_path / "b", "3.pdf")]
    listed = []
    real_scandir = os.scandir
    monkeypatch.setattr(rebuild_estimate.os, "scandir", lambda folder: listed.append(Path(folder).name) or real_scandir(folder))
    monkeypatch.setattr(Path, "stat", lambda *args, **kwargs: pytest.fail("asked for one PDF"))
    counts = rebuild_estimate.PageCounts(None, tmp_path)

    for number, path in enumerate(paths):
        counts.put(path, number)

    assert [counts.get(path) for path in paths] == [0, 1, 2]
    assert listed == ["a", "b"]


def test_page_counts_ask_pdf_by_pdf_in_a_folder_that_cannot_be_listed(monkeypatch, tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")

    def refuse(folder):
        raise PermissionError("no listing")

    monkeypatch.setattr(rebuild_estimate.os, "scandir", refuse)
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 3)

    assert counts.entries["a.pdf"]["size"] == pdf.stat().st_size
    assert counts.get(pdf) == 3


def test_page_counts_ask_for_a_pdf_added_to_its_folder_after_it_was_listed(tmp_path):
    first = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(first, 1)
    later = _pdf(tmp_path, "b.pdf")

    counts.put(later, 2)

    assert counts.get(later) == 2


def test_page_counts_keep_nothing_for_a_missing_pdf(tmp_path):
    counts = rebuild_estimate.PageCounts(None, tmp_path)

    counts.put(tmp_path / "missing.pdf", 12)

    assert counts.entries == {}


def test_page_counts_ignore_a_kept_entry_that_is_not_a_count(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    file = tmp_path / "counts.json"
    file.write_text('{"a.pdf": {"pages": "many"}}', encoding="utf-8")

    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) is None


def test_page_counts_key_a_pdf_outside_the_pdf_folder_by_its_full_path(tmp_path):
    pdf = _pdf(tmp_path / "elsewhere", "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path / "papers")

    counts.put(pdf, 3)

    assert list(counts.entries) == [pdf.as_posix()]
    assert counts.get(pdf) == 3


@pytest.mark.parametrize("content", [None, "not json", "[1, 2]"])
def test_a_missing_or_unreadable_file_of_page_counts_counts_as_empty(tmp_path, content):
    file = tmp_path / "counts.json"
    if content is not None:
        file.write_text(content, encoding="utf-8")

    assert rebuild_estimate.PageCounts.load(file, tmp_path).entries == {}


def test_a_file_of_page_counts_that_cannot_be_read_counts_as_empty(tmp_path):
    # A folder where the file should be cannot be read as one.
    (tmp_path / "counts.json").mkdir()

    assert rebuild_estimate.PageCounts.load(tmp_path / "counts.json", tmp_path).entries == {}


def test_saving_page_counts_keeps_the_counts_of_other_pdfs(tmp_path):
    file = tmp_path / "counts.json"
    first, second = _pdf(tmp_path, "a.pdf"), _pdf(tmp_path, "b.pdf")
    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(first, 1)
    counts.save()

    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(second, 2)
    counts.save()

    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    assert (kept.get(first), kept.get(second)) == (1, 2)


def test_saving_page_counts_keeps_those_another_estimate_saved_meanwhile(tmp_path):
    file = tmp_path / "counts.json"
    first, second = _pdf(tmp_path, "a.pdf"), _pdf(tmp_path, "b.pdf")
    mine = rebuild_estimate.PageCounts.load(file, tmp_path)
    other = rebuild_estimate.PageCounts.load(file, tmp_path)
    other.put(second, 2)
    other.save()

    mine.put(first, 1)
    mine.save()

    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    assert (kept.get(first), kept.get(second)) == (1, 2)


def test_saving_page_counts_writes_over_a_count_only_for_a_pdf_counted_again(tmp_path):
    file = tmp_path / "counts.json"
    pdf = _pdf(tmp_path, "a.pdf")
    stale = rebuild_estimate.PageCounts.load(file, tmp_path)
    stale.put(pdf, 1)
    stale.save()
    loaded = rebuild_estimate.PageCounts.load(file, tmp_path)
    newer = rebuild_estimate.PageCounts.load(file, tmp_path)
    newer.put(pdf, 5)
    newer.save()

    # Loaded before the newer count, but saving nothing new of its own.
    loaded.put(_pdf(tmp_path, "b.pdf"), 2)
    loaded.save()

    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) == 5


@pytest.fixture
def pauses(monkeypatch):
    """Record the pauses between tries instead of waiting them out."""
    taken = []
    monkeypatch.setattr(rebuild_estimate.time, "sleep", taken.append)
    return taken


def _locked_for(monkeypatch, name: str, tries: int, error: type[OSError] = PermissionError) -> list:
    """Make the first `tries` reads of the file called `name` fail as Windows does while it is in use."""
    real_read = Path.read_text
    calls = []

    def read(path, *args, **kwargs):
        if Path(path).name == name:
            calls.append(path)
            if len(calls) <= tries:
                raise error("in use")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    return calls


def _refused_for(monkeypatch, tries: int, error: type[OSError] = PermissionError) -> list:
    """Make the first `tries` moves into place fail as Windows does while the file is in use."""
    real_replace = os.replace
    calls = []

    def replace(source, target):
        calls.append(target)
        if len(calls) <= tries:
            raise error("in use")
        return real_replace(source, target)

    monkeypatch.setattr(rebuild_estimate.os, "replace", replace)
    return calls


def test_saving_page_counts_waits_out_a_file_briefly_locked_for_reading(monkeypatch, tmp_path, pauses):
    file = tmp_path / "counts.json"
    first, second = _pdf(tmp_path, "a.pdf"), _pdf(tmp_path, "b.pdf")
    other = rebuild_estimate.PageCounts.load(file, tmp_path)
    other.put(first, 1)
    other.save()
    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(second, 2)
    reads = _locked_for(monkeypatch, file.name, tries=2)

    counts.save()

    assert len(reads) == 3
    assert len(pauses) == 2
    monkeypatch.undo()
    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    # Saved now, with the other estimate's count kept.
    assert (kept.get(first), kept.get(second)) == (1, 2)


def test_saving_page_counts_gives_up_on_a_file_still_locked_after_the_last_try(monkeypatch, tmp_path, pauses):
    file = tmp_path / "counts.json"
    first, second = _pdf(tmp_path, "a.pdf"), _pdf(tmp_path, "b.pdf")
    other = rebuild_estimate.PageCounts.load(file, tmp_path)
    other.put(first, 1)
    other.save()
    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(second, 2)
    reads = _locked_for(monkeypatch, file.name, tries=rebuild_estimate.SAVE_ATTEMPTS)

    counts.save()

    assert len(reads) == rebuild_estimate.SAVE_ATTEMPTS
    assert len(pauses) == rebuild_estimate.SAVE_ATTEMPTS - 1
    monkeypatch.undo()
    # Nothing was written over the other estimate's count, and no part is left behind.
    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(first) == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.pdf", "b.pdf", "counts.json"]

    # The count is still saved with this estimate's next save.
    counts.save()

    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    assert (kept.get(first), kept.get(second)) == (1, 2)


def test_saving_page_counts_with_no_file_yet_saves_at_once_without_pausing(monkeypatch, tmp_path, pauses):
    file = tmp_path / "counts.json"
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(pdf, 3)
    reads = _locked_for(monkeypatch, file.name, tries=0)

    counts.save()

    assert len(reads) == 1
    assert pauses == []
    monkeypatch.undo()
    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) == 3


@pytest.mark.parametrize("content", ["not json", "[1, 2]"])
def test_saving_page_counts_writes_over_a_file_that_is_not_page_counts(tmp_path, pauses, content):
    file = tmp_path / "counts.json"
    file.write_text(content, encoding="utf-8")
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(pdf, 4)

    counts.save()

    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) == 4
    # A file that is not page counts is not waited on, as reading it again would not change it.
    assert pauses == []


def test_page_counts_briefly_refused_a_move_into_place_are_moved_on_a_later_try(monkeypatch, tmp_path, pauses):
    file = tmp_path / "counts.json"
    pdf = _pdf(tmp_path, "a.pdf")
    moves = _refused_for(monkeypatch, tries=2)
    counts = rebuild_estimate.PageCounts(file, tmp_path)
    counts.put(pdf, 1)

    counts.save()

    assert len(moves) == 3
    assert len(pauses) == 2
    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.pdf", "counts.json"]


def test_page_counts_that_cannot_be_moved_into_place_leave_no_part_written_behind(monkeypatch, tmp_path, pauses):
    moves = _refused_for(monkeypatch, tries=rebuild_estimate.SAVE_ATTEMPTS)
    counts = rebuild_estimate.PageCounts(tmp_path / "counts.json", tmp_path)
    counts.put(_pdf(tmp_path, "a.pdf"), 1)

    counts.save()

    assert len(moves) == rebuild_estimate.SAVE_ATTEMPTS
    assert len(pauses) == rebuild_estimate.SAVE_ATTEMPTS - 1
    assert [path.name for path in tmp_path.iterdir()] == ["a.pdf"]


def test_page_counts_whose_written_part_has_gone_are_not_moved_again(monkeypatch, tmp_path, pauses):
    # The part is named for this estimate, so once it has gone no later try can find it.
    moves = _refused_for(monkeypatch, tries=1, error=FileNotFoundError)
    counts = rebuild_estimate.PageCounts(tmp_path / "counts.json", tmp_path)
    counts.put(_pdf(tmp_path, "a.pdf"), 1)

    counts.save()

    assert len(moves) == 1
    assert pauses == []


def test_page_counts_without_a_file_are_not_saved(tmp_path):
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(_pdf(tmp_path, "a.pdf"), 1)

    counts.save()

    assert [path.name for path in tmp_path.iterdir()] == ["a.pdf"]


def test_page_counts_that_cannot_be_saved_never_stop_the_estimate(tmp_path, pauses):
    (tmp_path / "counts.json").mkdir()
    counts = rebuild_estimate.PageCounts(tmp_path / "counts.json", tmp_path)
    counts.put(_pdf(tmp_path, "a.pdf"), 1)

    counts.save()

    assert (tmp_path / "counts.json").is_dir()
    # The part written before the move is not left behind.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.pdf", "counts.json"]


def test_page_counts_file_is_beside_the_rebuild_log_in_the_index_folder():
    settings = _settings()
    settings.agent.index.index_directory = Path("index")

    assert rebuild_estimate.page_counts_file(settings) == Path("index") / "page_counts.json"


# read_sample with kept page counts


def _opening(opened: list):
    return lambda path: opened.append(path.name) or _Reader([_Page()] * 2)


def test_read_sample_takes_kept_counts_without_opening_the_pdfs(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(4)]
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    for path in paths:
        counts.put(path, 30)
    opened, readings = [], []

    # The time is up as soon as it starts, so only the one PDF that is always read is opened, for its text.
    rebuild_estimate.read_sample(
        paths, readings, seconds=1, clock=_ticks(0, 5), open_pdf=_opening(opened), order=list, counts=counts
    )

    assert opened == ["0.pdf"]
    assert [reading.pages for reading in readings] == [2, 30, 30, 30]
    assert [reading.kept for reading in readings] == [False, True, True, True]
    assert readings[0].text_read is True


def test_read_sample_spends_its_counting_time_on_pdfs_without_a_kept_count(tmp_path):
    # Each look at the clock takes a second; counting has 60% of the 20 seconds. Kept counts take no time, so the
    # time goes on the three PDFs without one, then on reading text.
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(6)]
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    for path in paths[:3]:
        counts.put(path, 30)
    opened, readings = [], []

    rebuild_estimate.read_sample(
        paths, readings, seconds=20, clock=_ticks(*range(100)), open_pdf=_opening(opened), order=list, counts=counts
    )

    assert [reading.pages for reading in readings] == [30, 30, 30, 2, 2, 2]
    # Text is read first from the PDFs already open, and the time is up before a PDF with a kept count is opened.
    assert opened == ["3.pdf", "4.pdf", "5.pdf"]
    assert [reading.text_read for reading in readings] == [False, False, False, True, True, True]


def test_read_sample_takes_the_kept_counts_before_opening_any_pdf(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(3)]
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(paths[2], 30)
    readings, seen = [], []

    def open_pdf(path):
        seen.append([reading.pages for reading in readings])
        return _Reader([_Page()] * 2)

    rebuild_estimate.read_sample(paths, readings, open_pdf=open_pdf, order=list, counts=counts)

    # Taken before the first PDF is opened, so a PDF slow to open cannot hold it back.
    assert seen[0] == [30]


def test_read_sample_opens_no_pdf_without_a_count_once_the_counting_time_is_up(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(3)]
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(paths[2], 30)
    opened, readings = [], []

    rebuild_estimate.read_sample(
        paths, readings, seconds=1, clock=_ticks(0, 5), open_pdf=_opening(opened), order=list, counts=counts
    )

    # The kept count is in hand, so the time is up before the others are counted; the kept PDF is the one
    # opened for its text, which also finds its real count.
    assert opened == ["2.pdf"]
    assert [(reading.pages, reading.text_read) for reading in readings] == [(2, True)]


def test_read_sample_keeps_the_counts_of_the_pdfs_it_opened(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(2)]
    file = tmp_path / "index" / "counts.json"

    rebuild_estimate.read_sample(
        paths, [], open_pdf=_opening([]), counts=rebuild_estimate.PageCounts.load(file, tmp_path)
    )

    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    assert [kept.get(path) for path in paths] == [2, 2]


def test_read_sample_keeps_no_count_for_a_pdf_that_could_not_be_opened(tmp_path):
    def open_pdf(path):
        raise ValueError("not a pdf")

    pdf = _pdf(tmp_path, "bad.pdf")
    file = tmp_path / "counts.json"

    rebuild_estimate.read_sample([pdf], [], open_pdf=open_pdf, counts=rebuild_estimate.PageCounts.load(file, tmp_path))

    # It may be a PDF the drive could not fetch in time, so it is tried again next time.
    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) is None


def test_read_sample_counts_the_rest_after_the_text_so_the_next_estimate_has_every_count(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(3)]
    file = tmp_path / "counts.json"
    readings = []

    rebuild_estimate.read_sample(
        paths,
        readings,
        seconds=1,
        clock=_ticks(0, 5),
        open_pdf=_opening([]),
        order=list,
        counts=rebuild_estimate.PageCounts.load(file, tmp_path),
    )

    # The estimate works from the one PDF counted in time; the others are counted afterwards for next time.
    assert len(readings) == 1
    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    assert [kept.get(path) for path in paths] == [2, 2, 2]


def test_read_sample_keeps_each_count_as_soon_as_it_is_made(tmp_path):
    # A PDF a synced drive must fetch can take seconds, so the counts made so far are not held back for it.
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(2)]
    file = tmp_path / "counts.json"
    seen = []

    def open_pdf(path):
        seen.append(rebuild_estimate.PageCounts.load(file, tmp_path).get(paths[0]))
        return _Reader([_Page()] * 2)

    rebuild_estimate.read_sample(
        paths, [], open_pdf=open_pdf, order=list, counts=rebuild_estimate.PageCounts.load(file, tmp_path)
    )

    assert seen == [None, 2]


def test_read_sample_keeps_the_count_of_a_kept_pdf_opened_for_its_text(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    file = tmp_path / "counts.json"
    counts = rebuild_estimate.PageCounts.load(file, tmp_path)
    counts.put(pdf, 30)
    counts.save()

    rebuild_estimate.read_sample(
        [pdf], [], open_pdf=_opening([]), counts=rebuild_estimate.PageCounts.load(file, tmp_path)
    )

    # Opening it for its text found its real count, which is kept in place of the old one.
    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(pdf) == 2


def test_read_sample_leaves_out_a_pdf_another_estimate_counted_meanwhile(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(2)]
    file = tmp_path / "counts.json"
    opened = []

    def open_pdf(path):
        opened.append(path.name)
        # Another estimate counts the second PDF while this one is reading the first.
        other = rebuild_estimate.PageCounts.load(file, tmp_path)
        other.put(paths[1], 9)
        other.save()
        return _Reader([_Page()])

    rebuild_estimate.read_sample(
        paths,
        [],
        seconds=1,
        clock=_ticks(0, 5),
        open_pdf=open_pdf,
        order=list,
        counts=rebuild_estimate.PageCounts.load(file, tmp_path),
    )

    assert opened == ["0.pdf"]
    assert rebuild_estimate.PageCounts.load(file, tmp_path).get(paths[1]) == 9


def test_read_sample_counts_nothing_more_without_a_file_to_keep_the_counts_in(tmp_path):
    paths = [_pdf(tmp_path, f"{n}.pdf") for n in range(3)]
    opened = []

    rebuild_estimate.read_sample(
        paths,
        [],
        seconds=1,
        clock=_ticks(0, 5),
        open_pdf=_opening(opened),
        order=list,
        counts=rebuild_estimate.PageCounts(None, tmp_path),
    )

    assert opened == ["0.pdf"]


def test_read_sample_reads_no_text_from_a_pdf_kept_with_no_pages(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 0)
    opened, readings = [], []

    rebuild_estimate.read_sample([pdf], readings, open_pdf=_opening(opened), counts=counts)

    assert opened == []
    assert readings == [PdfReading(pages=0, open_seconds=0.0, kept=True)]


def test_read_sample_counts_a_kept_pdf_as_empty_once_it_cannot_be_opened_for_its_text(tmp_path):
    def open_pdf(path):
        raise ValueError("not a pdf")

    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 30)
    readings = []

    rebuild_estimate.read_sample([pdf], readings, open_pdf=open_pdf, counts=counts)

    assert [(reading.pages, reading.kept, reading.text_read) for reading in readings] == [(0, False, False)]


def test_read_sample_keeps_no_count_for_a_pdf_left_over_that_cannot_be_opened(tmp_path):
    good, bad = _pdf(tmp_path, "a.pdf"), _pdf(tmp_path, "b.pdf")
    file = tmp_path / "counts.json"

    def open_pdf(path):
        if path == bad:
            raise ValueError("not a pdf")
        return _Reader([_Page()])

    rebuild_estimate.read_sample(
        [good, bad],
        [],
        seconds=1,
        clock=_ticks(0, 5),
        open_pdf=open_pdf,
        order=list,
        counts=rebuild_estimate.PageCounts.load(file, tmp_path),
    )

    kept = rebuild_estimate.PageCounts.load(file, tmp_path)
    assert (kept.get(good), kept.get(bad)) == (1, None)


def test_read_sample_counts_a_pdf_whose_kept_count_is_out_of_date(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    counts = rebuild_estimate.PageCounts(None, tmp_path)
    counts.put(pdf, 30)
    pdf.write_bytes(b"%PDF-1.4 replaced with a longer one")
    counts, readings = _next_estimate(counts), []

    rebuild_estimate.read_sample([pdf], readings, open_pdf=_opening([]), counts=counts)

    assert [(reading.pages, reading.kept) for reading in readings] == [(2, False)]
    assert counts.get(pdf) == 2


# Embedding price


def test_embedding_price_comes_from_litellms_price_list():
    assert rebuild_estimate.embedding_price(EMBEDDING) == litellm.model_cost[EMBEDDING]["input_cost_per_token"]


def test_embedding_price_is_none_for_a_model_litellm_does_not_price():
    assert rebuild_estimate.embedding_price("no-such-embedding") is None


# estimate_rebuild


def test_nothing_to_index_costs_nothing():
    result = rebuild_estimate.estimate_rebuild(_settings(), [], pdfs=0, citation_pdfs=0)

    assert result.total_cost == 0
    assert result.seconds == 0


def test_no_readings_leaves_the_cost_and_time_unknown():
    result = rebuild_estimate.estimate_rebuild(_settings(), [], pdfs=3, citation_pdfs=0)

    assert result.read == 0
    assert result.total_cost is None
    assert result.seconds is None


def test_embedding_tokens_count_each_passage_with_its_overlap():
    # 9,500 characters make two 5,000-character passages; the second repeats the last 250 of the first.
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading(characters=9500)], pdfs=1, citation_pdfs=0)

    assert result.embedding_tokens == round((9500 + 250) / estimate.CHARACTERS_PER_TOKEN)
    assert result.embedding_cost == pytest.approx(result.embedding_tokens * rebuild_estimate.embedding_price(EMBEDDING))


def test_embedding_tokens_use_the_tokens_counted_in_the_text_read():
    # 9,500 characters counted as 1,900 tokens: five characters a token, overlap included.
    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading(characters=9500, tokens=1900)], pdfs=1, citation_pdfs=0
    )

    assert result.embedding_tokens == round((9500 + 250) / 5)


def test_a_pdf_shorter_than_a_passage_is_sent_once_without_any_overlap():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading(characters=3000)], pdfs=1, citation_pdfs=0)

    assert result.embedding_tokens == 3000 // estimate.CHARACTERS_PER_TOKEN


def test_a_pdf_without_text_sends_nothing_to_the_embedding_model():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading(characters=0)], pdfs=1, citation_pdfs=0)

    assert result.embedding_tokens == 0


def test_the_pdfs_not_read_are_assumed_to_be_like_those_read():
    one = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=1, citation_pdfs=0)
    many = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=10, citation_pdfs=0)
    fixed = rebuild_estimate.START_AND_FINISH_SECONDS

    assert many.read == 1
    assert many.pages == 10 * one.pages
    assert many.embedding_tokens == pytest.approx(10 * one.embedding_tokens, abs=10)
    # Starting and finishing the rebuild take the same time however many PDFs there are.
    assert many.seconds - fixed == pytest.approx(10 * (one.seconds - fixed))


def test_an_unpriced_embedding_model_leaves_the_cost_unknown():
    result = rebuild_estimate.estimate_rebuild(
        _settings(embedding="no-such-embedding"), [_reading()], pdfs=1, citation_pdfs=0
    )

    assert result.embedding_cost is None
    assert result.total_cost is None


def test_pdfs_without_a_paper_list_row_pay_the_answer_model_to_read_their_citation():
    without = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=0)
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=3)

    assert without.citation_cost == 0
    # Each of the PDFs has 3,000 characters a page; PaperQA reads the citation from the first three pages, cut to
    # one passage of 5,000 characters: 1,250 tokens.
    one_pdf = estimate.call_cost(
        MODEL,
        rebuild_estimate.citation_input_tokens(1250),
        rebuild_estimate.CITATION_OUTPUT_TOKENS,
    ) + estimate.call_cost(
        MODEL, rebuild_estimate.STRUCTURED_CITATION_INPUT_TOKENS, rebuild_estimate.CITATION_OUTPUT_TOKENS
    )
    assert result.citation_cost == pytest.approx(3 * one_pdf)
    assert result.total_cost == pytest.approx(result.embedding_cost + result.citation_cost)
    assert result.seconds > without.seconds


def test_without_looking_citations_up_paperqa_asks_once_for_each():
    # The app turns PaperQA's use_doc_details off, so the citation is not read back as JSON to look it up.
    twice = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=3)
    once = rebuild_estimate.estimate_rebuild(_settings(doc_details=False), [_reading()], pdfs=4, citation_pdfs=3)
    read = estimate.call_cost(
        MODEL, rebuild_estimate.citation_input_tokens(1250), rebuild_estimate.CITATION_OUTPUT_TOKENS
    )

    assert (twice.citation_calls, once.citation_calls) == (2, 1)
    assert once.citation_cost == pytest.approx(3 * read)
    assert twice.seconds - once.seconds == pytest.approx(
        3 * estimate.call_seconds(rebuild_estimate.CITATION_OUTPUT_TOKENS)
    )


def test_citation_input_is_the_prompt_and_the_first_passage():
    assert rebuild_estimate.citation_input_tokens(500) == (
        estimate.count_prompt_tokens(rebuild_estimate.citation_prompt) + 500
    )


def _citation_cost(first_passage_tokens: int) -> float:
    return estimate.call_cost(
        MODEL, rebuild_estimate.citation_input_tokens(first_passage_tokens), rebuild_estimate.CITATION_OUTPUT_TOKENS
    ) + estimate.call_cost(
        MODEL, rebuild_estimate.STRUCTURED_CITATION_INPUT_TOKENS, rebuild_estimate.CITATION_OUTPUT_TOKENS
    )


def test_citation_reading_sends_only_the_first_three_pages():
    # 1,000 characters a page: the first three pages are 3,000 characters, 750 tokens.
    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading(pages=10, characters=10000)], pdfs=1, citation_pdfs=1
    )

    assert result.citation_cost == pytest.approx(_citation_cost(750))


def test_citation_reading_sends_a_short_pdfs_whole_text():
    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading(pages=1, characters=2000)], pdfs=1, citation_pdfs=1
    )

    assert result.citation_cost == pytest.approx(_citation_cost(500))


def test_citation_reading_counts_the_first_pages_of_pdfs_whose_text_was_not_read():
    counted = PdfReading(pages=40, open_seconds=0.25)

    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading(pages=10, characters=10000), counted], pdfs=2, citation_pdfs=2
    )

    assert result.citation_cost == pytest.approx(2 * _citation_cost(750))


def test_reading_citations_with_a_local_model_costs_nothing():
    result = rebuild_estimate.estimate_rebuild(
        _settings(llm="ollama/llama3"), [_reading()], pdfs=1, citation_pdfs=1, local=True
    )

    assert result.citation_cost == 0
    assert result.local is True


def test_reading_citations_with_an_unpriced_model_leaves_the_cost_unknown():
    result = rebuild_estimate.estimate_rebuild(_settings(llm="no-such-model"), [_reading()], pdfs=1, citation_pdfs=1)

    assert result.citation_cost is None
    assert result.total_cost is None


@pytest.mark.parametrize("media", [False, True, MultimodalOptions.ON_WITHOUT_ENRICHMENT])
def test_no_enrichment_means_no_pictures_are_paid_for(media):
    result = rebuild_estimate.estimate_rebuild(_settings(media=media), [_reading()], pdfs=1, citation_pdfs=0)

    if media is True:
        # True turns enrichment on as well.
        assert result.enrichment_model is not None
    else:
        assert result.enrichment_model is None
        assert result.pictures == 0
        assert result.enrichment_cost == 0


def test_enrichment_pays_one_call_for_each_picture_guessed_from_a_typical_page():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT)

    result = rebuild_estimate.estimate_rebuild(settings, [_reading(pages=10)], pdfs=1, citation_pdfs=0)

    assert result.enrichment_model == settings.parsing.enrichment_llm
    assert result.pictures == round(10 * estimate.PICTURES_PER_PAGE)
    per_call = estimate.call_cost(
        settings.parsing.enrichment_llm,
        rebuild_estimate.enrichment_input_tokens(settings, 3000, 10),
        rebuild_estimate.ENRICHMENT_OUTPUT_TOKENS,
    )
    assert result.enrichment_cost == pytest.approx(10 * estimate.PICTURES_PER_PAGE * per_call)
    assert result.total_cost == pytest.approx(result.embedding_cost + result.enrichment_cost)


def test_enrichment_with_whole_page_pictures_pays_for_every_page():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT, whole_page=True)

    result = rebuild_estimate.estimate_rebuild(settings, [_reading(pages=10)], pdfs=1, citation_pdfs=0)

    assert result.pictures == 10
    assert result.whole_page is True


def test_enrichment_with_an_unpriced_model_leaves_the_cost_unknown():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT)
    settings.parsing.enrichment_llm = "no-such-model"

    result = rebuild_estimate.estimate_rebuild(settings, [_reading()], pdfs=1, citation_pdfs=0)

    assert result.enrichment_cost is None
    assert result.total_cost is None


def test_enrichment_input_counts_the_picture_and_the_pages_around_it():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT)
    width, height = estimate.picture_pixels(settings)

    tokens = rebuild_estimate.enrichment_input_tokens(settings, 2000, pages_per_pdf=10)

    picture = estimate.count_picture_tokens(settings.parsing.enrichment_llm, width, height)
    prompt = estimate.count_prompt_tokens(settings.parsing.enrichment_prompt)
    # A radius of one page: the picture's own page and one either side.
    assert tokens == picture + prompt + 3 * 2000 // estimate.CHARACTERS_PER_TOKEN


def test_enrichment_input_never_counts_more_pages_than_the_pdf_has():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT)
    width, height = estimate.picture_pixels(settings)

    # PaperQA sends a one-page PDF's picture with that one page only.
    tokens = rebuild_estimate.enrichment_input_tokens(settings, 2000, pages_per_pdf=1)

    picture = estimate.count_picture_tokens(settings.parsing.enrichment_llm, width, height)
    prompt = estimate.count_prompt_tokens(settings.parsing.enrichment_prompt)
    assert tokens == picture + prompt + 2000 // estimate.CHARACTERS_PER_TOKEN


def test_enrichment_input_with_a_radius_of_all_pages_counts_the_whole_pdf():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT, radius=-1)
    smaller = rebuild_estimate.enrichment_input_tokens(settings, 2000, pages_per_pdf=3)

    assert rebuild_estimate.enrichment_input_tokens(settings, 2000, pages_per_pdf=20) == (
        smaller + 17 * 2000 // estimate.CHARACTERS_PER_TOKEN
    )


def test_enrichment_adds_time_for_each_pdf_with_pictures():
    off = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=2, citation_pdfs=0)
    on = rebuild_estimate.estimate_rebuild(
        _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT), [_reading()], pdfs=2, citation_pdfs=0
    )

    assert on.seconds == pytest.approx(off.seconds + 2 * estimate.call_seconds(rebuild_estimate.ENRICHMENT_OUTPUT_TOKENS))


def test_pdfs_only_counted_are_taken_to_hold_as_much_text_per_page_as_those_read():
    counted = PdfReading(pages=40, open_seconds=0.25)

    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading(pages=10, characters=20000, seconds=1), counted], pdfs=2, citation_pdfs=0
    )
    both_read = rebuild_estimate.estimate_rebuild(
        _settings(),
        [_reading(pages=10, characters=20000, seconds=1), _reading(pages=40, characters=80000, seconds=4, open_seconds=0.25)],
        pdfs=2,
        citation_pdfs=0,
    )

    assert result.pages == 50
    assert result.embedding_tokens == both_read.embedding_tokens
    assert result.seconds == pytest.approx(both_read.seconds)


def test_without_any_text_read_the_counted_pages_send_nothing_to_embed():
    result = rebuild_estimate.estimate_rebuild(
        _settings(), [PdfReading(pages=10, open_seconds=0.1)], pdfs=1, citation_pdfs=0
    )

    assert result.pages == 10
    assert result.embedding_tokens == 0


def test_the_time_counts_opening_each_pdf_and_reading_its_pages():
    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading(seconds=2, open_seconds=0.5)], pdfs=1, citation_pdfs=0
    )

    assert result.seconds == pytest.approx(2.5 + rebuild_estimate.PDF_SECONDS + rebuild_estimate.START_AND_FINISH_SECONDS)


def test_the_time_counts_reading_each_pdf_and_one_embedding_call():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading(seconds=2)], pdfs=1, citation_pdfs=0)

    assert result.seconds == pytest.approx(2 + rebuild_estimate.PDF_SECONDS + rebuild_estimate.START_AND_FINISH_SECONDS)


def test_pdfs_with_a_kept_count_take_as_long_to_open_as_those_opened():
    kept = PdfReading(pages=10, open_seconds=0.0, kept=True)
    opened = [_reading(seconds=0, open_seconds=1.0), _reading(seconds=0, open_seconds=3.0)]

    result = rebuild_estimate.estimate_rebuild(_settings(), [*opened, kept], pdfs=3, citation_pdfs=0)

    assert result.kept == 1
    assert result.seconds == pytest.approx(
        1 + 3 + 2 + 3 * rebuild_estimate.PDF_SECONDS + rebuild_estimate.START_AND_FINISH_SECONDS
    )


def test_pdfs_with_a_kept_count_add_no_opening_time_when_none_was_opened():
    kept = PdfReading(pages=10, open_seconds=0.0, kept=True)

    result = rebuild_estimate.estimate_rebuild(_settings(), [kept], pdfs=1, citation_pdfs=0)

    assert result.pages == 10
    assert result.seconds == pytest.approx(rebuild_estimate.PDF_SECONDS + rebuild_estimate.START_AND_FINISH_SECONDS)


def test_a_full_library_takes_about_as_long_as_the_measured_full_rebuild():
    # 27 Nov 2026: 120 PDFs (3,163 pages, which PaperQA read in 163 seconds), one citation call each, took 948
    # seconds from start to end.
    readings = [_reading(pages=3163 / 120, characters=60000, seconds=163 / 120)]

    result = rebuild_estimate.estimate_rebuild(
        _settings(doc_details=False), readings, pdfs=120, citation_pdfs=120
    )

    assert result.seconds == pytest.approx(948, rel=0.1)


def test_pdfs_indexed_side_by_side_take_less_time():
    one = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=0)
    two = rebuild_estimate.estimate_rebuild(_settings(concurrency=2), [_reading()], pdfs=4, citation_pdfs=0)
    fixed = rebuild_estimate.START_AND_FINISH_SECONDS

    assert two.seconds - fixed == pytest.approx((one.seconds - fixed) / 2)


# estimate_files


def test_estimate_files_reads_the_pdfs_to_index_and_counts_those_whose_citation_is_read(tmp_path):
    paper_dir = TINY_PDF.parent
    settings = _settings()
    settings.agent.index.index_directory = tmp_path / "index"
    settings.agent.index.manifest_file = _manifest(tmp_path, [str(Path(TINY_PDF.name))])

    result = rebuild_estimate.estimate_files(settings, paper_dir, [TINY_PDF.name, "missing.pdf"])

    assert result.pdfs == 2
    assert result.read == 2
    assert result.citation_pdfs == 1
    # The missing PDF is read as empty, so only the real one has pages.
    assert result.pages == 1
    # The tiny PDF's text was counted with the embedding model's tokenizer.
    assert 0 < result.embedding_tokens < 100


def test_estimate_files_reads_nothing_when_nothing_needs_indexing(monkeypatch):
    monkeypatch.setattr(rebuild_estimate, "read_sample_in_time", lambda *args, **kwargs: pytest.fail("read"))

    result = rebuild_estimate.estimate_files(_settings(), Path("papers"), [])

    assert result.pdfs == 0


def test_estimate_files_keeps_the_page_counts_in_the_index_folder_for_the_next_estimate(monkeypatch, tmp_path):
    settings = _settings()
    settings.agent.index.index_directory = tmp_path / "index"
    rebuild_estimate.estimate_files(settings, TINY_PDF.parent, [TINY_PDF.name])
    file = tmp_path / "index" / rebuild_estimate.PAGE_COUNTS_NAME
    assert rebuild_estimate.PageCounts.load(file, TINY_PDF.parent).get(TINY_PDF) == 1

    given = []
    read = rebuild_estimate.read_sample_in_time
    monkeypatch.setattr(
        rebuild_estimate,
        "read_sample_in_time",
        lambda paths, **kwargs: given.append(kwargs["counts"]) or read(paths, **kwargs),
    )
    result = rebuild_estimate.estimate_files(settings, TINY_PDF.parent, [TINY_PDF.name])

    assert (given[0].file, given[0].get(TINY_PDF)) == (file, 1)
    assert result.pages == 1


# estimate_files comparing the PDFs in scope (#204)


def _library(tmp_path) -> tuple[Settings, Path]:
    settings = _settings()
    settings.agent.index.index_directory = tmp_path / "index"
    papers = tmp_path / "papers"
    for name in ("old.pdf", "sub/new.pdf"):
        _pdf(papers, name, TINY_PDF.read_bytes())
    return settings, papers


def test_estimate_files_finds_a_new_copy_of_an_indexed_pdf(tmp_path):
    settings, papers = _library(tmp_path)

    result = rebuild_estimate.estimate_files(
        settings, papers, ["sub/new.pdf"], in_scope={"old.pdf", "sub/new.pdf"}
    )

    assert (result.pdfs, result.pages) == (1, 1)
    group = result.identical.groups[0]
    assert (group.indexed, group.to_index) == (("old.pdf",), ("sub/new.pdf",))
    # Kept beside the page counts, so the next estimate reads neither again.
    file = tmp_path / "index" / rebuild_estimate.PDF_HASHES_NAME
    assert set(json.loads(file.read_text(encoding="utf-8"))) == {"old.pdf", "sub/new.pdf"}


def test_estimate_files_still_compares_the_pdfs_when_none_needs_indexing(tmp_path):
    settings, papers = _library(tmp_path)

    result = rebuild_estimate.estimate_files(settings, papers, [], in_scope={"old.pdf", "sub/new.pdf"})

    assert result.pdfs == 0
    assert (result.identical.copies, result.identical.paid) == (1, 0)


def test_estimate_files_compares_nothing_unless_given_the_pdfs_in_scope(tmp_path):
    settings, papers = _library(tmp_path)

    assert rebuild_estimate.estimate_files(settings, papers, ["old.pdf"]).identical is None
    assert not (tmp_path / "index" / rebuild_estimate.PDF_HASHES_NAME).exists()


@pytest.mark.parametrize("spent, left", [(5.0, 2.0), (7.5, 0.0)])
def test_comparing_the_pdfs_shares_the_estimates_time_limit(monkeypatch, tmp_path, spent, left):
    settings, papers = _library(tmp_path)
    waits = []
    monkeypatch.setattr(rebuild_estimate, "read_sample_in_time", lambda *args, **kwargs: [])
    monkeypatch.setattr(rebuild_estimate.time, "perf_counter", _ticks(100.0, 100.0 + spent))
    monkeypatch.setattr(rebuild_estimate.identical_pdfs.Comparison, "start", lambda self: self)
    monkeypatch.setattr(
        rebuild_estimate.identical_pdfs.Comparison, "result", lambda self, wait=0.0: waits.append(wait)
    )

    rebuild_estimate.estimate_files(settings, papers, ["old.pdf"], in_scope={"old.pdf"})

    assert waits == [pytest.approx(left)]


def test_pdf_hashes_and_page_counts_keep_their_own_kind_of_value(tmp_path):
    pdf = _pdf(tmp_path, "a.pdf")
    hashes = rebuild_estimate.PdfHashes(tmp_path / "hashes.json", tmp_path)
    hashes.put(pdf, "abc")
    hashes.save()

    assert rebuild_estimate.PdfHashes.load(tmp_path / "hashes.json", tmp_path).get(pdf) == "abc"
    entry = json.loads((tmp_path / "hashes.json").read_text(encoding="utf-8"))["a.pdf"]
    assert entry == {"sha256": "abc", "size": pdf.stat().st_size, "mtime_ns": pdf.stat().st_mtime_ns}
    assert rebuild_estimate.PageCounts.load(tmp_path / "hashes.json", tmp_path).get(pdf) is None


# citation_pdfs


def _manifest(folder: Path, locations: list[str], citation: str = "Someone (2020)") -> Path:
    manifest = folder / "manifest.csv"
    rows = "".join(f'"{location}",A title,{citation},\n' for location in locations)
    manifest.write_text("file_location,title,citation,doi\n" + rows, encoding="utf-8")
    return manifest


def test_no_pdfs_means_no_citations_and_no_paper_list_read(monkeypatch, tmp_path):
    monkeypatch.setattr(rebuild_estimate.anyio, "run", lambda *args: pytest.fail("read the paper list"))
    settings = _settings()
    settings.agent.index.manifest_file = _manifest(tmp_path, ["a.pdf"])

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, []) == 0


def test_without_a_paper_list_every_pdfs_citation_is_read(tmp_path):
    settings = _settings()
    settings.agent.index.manifest_file = None

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["a.pdf", "sub/b.pdf"]) == 2


def test_a_pdf_whose_row_paperqa_finds_has_its_citation_already(tmp_path):
    settings = _settings()
    settings.agent.index.manifest_file = _manifest(tmp_path, ["a.pdf", "sub/b.pdf"])

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["a.pdf", "sub/b.pdf"]) == 0


def test_a_row_without_a_citation_has_its_citation_read(tmp_path):
    # The app leaves such rows out of what PaperQA is given, so PaperQA reads the citation from the PDF (#160).
    settings = _settings()
    settings.agent.index.manifest_file = _manifest(tmp_path, ["a.pdf"], citation="")

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["a.pdf"]) == 1


def test_rows_are_found_whichever_slashes_they_are_written_with(tmp_path):
    # PaperQA looks a PDF up by its path as the computer writes it, and the app keys the rows the same way (#160).
    settings = _settings()
    settings.agent.index.manifest_file = _manifest(tmp_path, ["a.pdf", "sub/b.pdf", "sub\\c.pdf"])

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["a.pdf", "sub/b.pdf", "sub/c.pdf"]) == 0


def test_the_paper_list_is_read_with_the_apps_reader_whatever_paperqa_has_been_given(monkeypatch, tmp_path):
    import paperqa.agents.search as search

    monkeypatch.setattr(search, "maybe_get_manifest", lambda *args: pytest.fail("used PaperQA's own reader"))
    settings = _settings()
    settings.agent.index.manifest_file = _manifest(tmp_path, ["sub/b.pdf"])

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["sub/b.pdf"]) == 0


def test_paperqa_also_finds_a_row_by_the_pdfs_full_path(tmp_path):
    settings = _settings()
    settings.agent.index.manifest_file = _manifest(tmp_path, [str(tmp_path.absolute() / "sub" / "b.pdf")])

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["sub/b.pdf", "c.pdf"]) == 1


def test_paperqa_finds_a_paper_list_named_from_the_pdf_folder(tmp_path, monkeypatch):
    # Run from a folder with no manifest.csv: the main checkout has one, and PaperQA would find it first.
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    _manifest(tmp_path, ["a.pdf"])
    settings = _settings()
    settings.agent.index.paper_directory = str(tmp_path)
    settings.agent.index.manifest_file = "manifest.csv"

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["a.pdf"]) == 0


def test_a_paper_list_that_is_missing_gives_no_citations(tmp_path):
    settings = _settings()
    settings.agent.index.manifest_file = tmp_path / "missing.csv"

    assert rebuild_estimate.citation_pdfs(settings, tmp_path, ["a.pdf"]) == 1


# Wording


@pytest.mark.parametrize(
    "cost, words",
    [
        (None, "cost not known"),
        (0, "nothing"),
        (0.004, "less than 1 cent"),
        (0.012, "about 2 cents"),
        (0.5, "about 50 cents"),
        (3.456, "about $3.46"),
    ],
)
def test_describe_cost(cost, words):
    assert rebuild_estimate.describe_cost(cost) == words


@pytest.mark.parametrize(
    "seconds, words",
    [
        (None, "time not known"),
        (20, "under a minute"),
        (61, "about 2 minutes"),
        (3599, "about 60 minutes"),
        (5400, "about 1.5 hours"),
    ],
)
def test_describe_time(seconds, words):
    assert rebuild_estimate.describe_time(seconds) == words


def test_describe_says_nothing_is_paid_when_no_pdf_needs_indexing():
    lines = rebuild_estimate.describe(_estimate(pdfs=0, read=0))

    assert lines == [rebuild_estimate.NOTHING_TO_INDEX_NOTE]


def test_describe_says_when_no_pdf_could_be_read_in_time():
    lines = rebuild_estimate.describe(_estimate(read=0, embedding_cost=None, seconds=None))

    assert len(lines) == 1
    assert "`text-embedding-3-small`" in lines[0]
    assert "None of the 2 PDFs could be read quickly enough" in lines[0]


def test_describe_still_warns_about_enrichment_when_no_pdf_could_be_read_in_time():
    lines = rebuild_estimate.describe(
        _estimate(read=0, embedding_cost=None, seconds=None, enrichment_model="gpt-4o", enrichment_cost=None)
    )

    assert len(lines) == 2
    assert "`gpt-4o` is also paid to describe every image and table" in lines[1]


def test_describe_gives_the_embedding_cost_and_a_rough_total():
    lines = rebuild_estimate.describe(_estimate(pages=1234, embedding_tokens=987654))

    assert lines[0] == (
        "2 PDFs will be indexed: about 1,234 pages, sent to the embedding model `text-embedding-3-small` as about "
        "987,654 tokens. Embeddings: less than 1 cent"
    )
    assert "Rough total: less than 1 cent, under a minute" in lines
    assert lines[-1] == rebuild_estimate.describe_sample(2, 2)
    assert not any("citation" in line or "enrichment" in line for line in lines)


def test_describe_explains_the_citation_calls():
    lines = rebuild_estimate.describe(_estimate(citation_pdfs=1, citation_cost=0.0002))

    assert (
        "The paper list gives no citation for 1 of these PDFs, so `gpt-4o-mini` is asked twice for it to "
        "read its citation: less than 1 cent"
    ) in lines


def test_describe_explains_the_citation_calls_for_several_pdfs():
    lines = rebuild_estimate.describe(_estimate(citation_pdfs=2, citation_cost=0.0004))

    assert (
        "The paper list gives no citation for 2 of these PDFs, so `gpt-4o-mini` is asked twice for each to "
        "read its citation: less than 1 cent"
    ) in lines


def test_describe_says_when_each_citation_takes_one_call():
    lines = rebuild_estimate.describe(_estimate(citation_pdfs=2, citation_calls=1, citation_cost=0.0004))

    assert (
        "The paper list gives no citation for 2 of these PDFs, so `gpt-4o-mini` is asked once for each to "
        "read its citation: less than 1 cent"
    ) in lines


def test_describe_explains_the_citation_calls_of_a_local_model():
    lines = rebuild_estimate.describe(_estimate(citation_pdfs=2, citation_model="ollama/llama3", local=True))

    assert any(
        line.startswith("The paper list gives no citation for 2 of these PDFs")
        and line.endswith(rebuild_estimate.LOCAL_NOTE)
        for line in lines
    )


def test_describe_says_the_enrichment_part_is_a_guess():
    lines = rebuild_estimate.describe(_estimate(enrichment_model="gpt-4o", pictures=1400, enrichment_cost=2.5))

    line = next(line for line in lines if "enrichment" in line)
    assert "the model `gpt-4o` is also paid to describe every image and table" in line
    assert "about 1,400 pictures, one call each: about $2.50" in line
    assert line.endswith(rebuild_estimate.PICTURE_GUESS_NOTE)


def test_describe_says_whole_page_pictures_are_one_for_each_page():
    lines = rebuild_estimate.describe(
        _estimate(enrichment_model="gpt-4o", pictures=20, enrichment_cost=0.1, whole_page=True)
    )

    line = next(line for line in lines if "enrichment" in line)
    assert line.endswith(rebuild_estimate.WHOLE_PAGE_NOTE)


def test_describe_sample_says_when_only_some_pdfs_were_read():
    assert rebuild_estimate.describe_sample(12, 140) == (
        "Worked out from 12 of the 140 PDFs, counting their pages and reading a page of some, because "
        "reading them all would hold up the page. The rest are assumed to be like them"
    )


def test_describe_sample_says_when_every_pdf_was_read():
    assert rebuild_estimate.describe_sample(3, 3) == "Worked out from all 3 PDFs, counting their pages and reading a page of some"


def test_describe_sample_says_when_page_counts_were_kept_from_earlier_estimates():
    assert rebuild_estimate.describe_sample(120, 120, kept=115) == (
        "Worked out from the page counts of all 120 PDFs, 115 of them kept from earlier estimates, "
        "and a page read from some"
    )


def test_describe_sample_still_says_it_is_a_sample_when_some_counts_were_kept():
    assert rebuild_estimate.describe_sample(100, 120, kept=90) == rebuild_estimate.describe_sample(100, 120)


def test_describe_passes_on_the_kept_page_counts():
    lines = rebuild_estimate.describe(_estimate(kept=2))

    assert lines[-1] == rebuild_estimate.describe_sample(2, 2, kept=2)


def test_total_cost_adds_up_the_parts():
    assert _estimate(embedding_cost=0.1, citation_cost=0.2, enrichment_cost=0.3).total_cost == pytest.approx(0.6)


# The estimate's tokens for each part, compared after the rebuild with the usage the responses reported (#172).


def test_citation_tokens_count_what_is_sent_and_received_for_each_citation_read():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=3)

    one_pdf = (
        rebuild_estimate.citation_input_tokens(1250)
        + rebuild_estimate.CITATION_OUTPUT_TOKENS
        + rebuild_estimate.STRUCTURED_CITATION_INPUT_TOKENS
        + rebuild_estimate.CITATION_OUTPUT_TOKENS
    )
    assert result.citation_tokens == 3 * one_pdf


def test_citation_tokens_count_one_call_each_without_looking_citations_up():
    result = rebuild_estimate.estimate_rebuild(_settings(doc_details=False), [_reading()], pdfs=4, citation_pdfs=3)

    assert result.citation_tokens == 3 * (
        rebuild_estimate.citation_input_tokens(1250) + rebuild_estimate.CITATION_OUTPUT_TOKENS
    )


def test_citation_tokens_are_still_counted_for_a_local_model():
    # A local model is free, but its responses still report the tokens it was sent.
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=3, local=True)

    assert result.citation_cost == 0
    assert result.citation_tokens > 0


def test_no_citations_read_means_no_citation_tokens():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=4, citation_pdfs=0)

    assert result.citation_tokens == 0


def test_enrichment_tokens_count_each_picture_call_sent_and_received():
    settings = _settings(media=MultimodalOptions.ON_WITH_ENRICHMENT)

    result = rebuild_estimate.estimate_rebuild(settings, [_reading(pages=10)], pdfs=1, citation_pdfs=0)

    per_call = rebuild_estimate.enrichment_input_tokens(settings, 3000, 10) + rebuild_estimate.ENRICHMENT_OUTPUT_TOKENS
    assert result.enrichment_tokens == round(10 * estimate.PICTURES_PER_PAGE * per_call)


def test_no_enrichment_means_no_enrichment_tokens():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading(pages=10)], pdfs=1, citation_pdfs=0)

    assert result.enrichment_tokens == 0


def test_nothing_to_index_has_no_citation_or_enrichment_tokens():
    result = rebuild_estimate.estimate_rebuild(_settings(), [], pdfs=0, citation_pdfs=0)

    assert (result.citation_tokens, result.enrichment_tokens) == (0, 0)


def test_pdfs_that_could_not_be_read_have_no_citation_or_enrichment_tokens():
    result = rebuild_estimate.estimate_rebuild(_settings(), [], pdfs=3, citation_pdfs=3)

    assert (result.citation_tokens, result.enrichment_tokens) == (0, 0)


# Local embedding and picture models.


LOCAL_MODEL = {"provider": "ollama", "address": "http://localhost:11434", "model": "a-model"}


def _local_settings(*keys, **changes):
    from pdf_research_assistant import settings_groups

    settings = _settings(**changes)
    for key in keys:
        settings_groups.get_setting(key).write(settings, LOCAL_MODEL)
    return settings


def test_a_local_embedding_model_costs_nothing_and_gives_no_time():
    result = rebuild_estimate.estimate_rebuild(_local_settings("embedding"), [_reading()], pdfs=1, citation_pdfs=0)

    assert result.local_embedding is True
    assert result.embedding_cost == result.total_cost == 0.0
    assert result.embedding_tokens > 0
    assert result.seconds is None
    assert result.local_time is True
    lines = rebuild_estimate.describe(result)
    assert lines[0].endswith(f"Embeddings: {rebuild_estimate.LOCAL_NOTE}")
    assert "Rough total: nothing, time not estimated, as it depends on your computer" in lines


def test_openai_models_still_give_a_time():
    result = rebuild_estimate.estimate_rebuild(_settings(), [_reading()], pdfs=1, citation_pdfs=1)

    assert result.seconds > 0
    assert result.local_time is False
    assert result.local_embedding is result.local_pictures is False


@pytest.mark.parametrize(("citation_pdfs", "local_time"), [(0, False), (1, True)])
def test_a_local_answer_model_changes_the_time_only_when_it_reads_citations(citation_pdfs, local_time):
    result = rebuild_estimate.estimate_rebuild(
        _settings(), [_reading()], pdfs=1, citation_pdfs=citation_pdfs, local=True
    )

    assert result.local_time is local_time
    assert (result.seconds is None) is local_time


def test_a_local_picture_model_costs_nothing():
    settings = _local_settings("enrichment_llm", media=True)

    result = rebuild_estimate.estimate_rebuild(settings, [_reading()], pdfs=1, citation_pdfs=0)

    assert result.local_pictures is True
    assert result.enrichment_cost == 0.0
    assert result.pictures > 0
    assert result.seconds is None
    [line] = [line for line in rebuild_estimate.describe(result) if "Images and tables" in line]
    assert "the model `ollama/a-model` is also asked to describe every image and table" in line
    assert rebuild_estimate.LOCAL_NOTE in line
    assert "paid" not in line


def test_a_local_picture_model_changes_nothing_while_pictures_are_not_described():
    settings = _local_settings("enrichment_llm", media=False)

    result = rebuild_estimate.estimate_rebuild(settings, [_reading()], pdfs=1, citation_pdfs=0)

    assert result.local_pictures is False
    assert result.seconds > 0


def test_describe_does_not_say_local_embeddings_cost_money_when_no_pdf_could_be_read():
    result = rebuild_estimate.estimate_rebuild(_local_settings("embedding"), [], pdfs=2, citation_pdfs=0)

    [line] = rebuild_estimate.describe(result)
    assert "costs money" not in line
    assert rebuild_estimate.LOCAL_NOTE in line


@pytest.mark.parametrize(
    ("changes", "paid"),
    [
        ({}, True),
        ({"embedding_cost": 0.0, "local_embedding": True}, False),
        ({"embedding_cost": 0.0, "local_embedding": True, "enrichment_cost": None}, True),
        ({"embedding_cost": 0.0, "local_embedding": True, "citation_cost": 0.01}, True),
    ],
)
def test_paid_says_whether_a_rebuild_can_cost_anything(changes, paid):
    assert _estimate(**changes).paid is paid


def test_a_fully_local_rebuild_is_free_even_when_no_pdf_could_be_read():
    unread = rebuild_estimate.estimate_rebuild(
        _local_settings("embedding", "enrichment_llm", media=True), [], pdfs=2, citation_pdfs=2, local=True
    )

    assert unread.paid is False
