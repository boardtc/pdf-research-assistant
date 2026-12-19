"""A rough cost and time for a rebuild, worked out before it starts and without any paid call.

A rebuild indexes only the PDFs the index does not list yet, and those that failed before. For each one PaperQA:

- reads the PDF and splits its text into passages of `reader_config["chunk_chars"]` characters, each repeating
  the last `reader_config["overlap"]` of the one before, and sends them to the embedding model
  (`settings.embedding`) in one call;
- when the paper list gives no citation for the PDF, asks the answer model (`settings.llm`) to read the PDF's
  citation from its first three pages, and with `parsing.use_doc_details` on (the app turns it off) asks again to
  read the citation back as JSON, to look the paper up online;
- with images and tables on with enrichment, asks `parsing.enrichment_llm` to describe each picture, sent with
  the text of the pages around it (`parsing.enrichment_page_radius`).

The PDFs are read locally. Reading every page of a large library takes minutes, and PDFs on a synced drive may
have to be fetched first, so the PDFs are read for a few seconds only, and the rest are assumed to be like them.
Most of that time goes on counting pages, which matters most: PDFs differ far more in length than in how much text
a page holds, and a library usually has a few books among many short papers, so a small sample can be several times
out either way. On a library of 120 PDFs (27 Nov 2026), a sample of 12 that happened to include a 289-page book put
the library at 6,600 pages against its real 3,163. Counting the pages from the count each PDF records took 3.4 to
6.4 seconds for the whole of that library, even with the PDFs fetched, so a busy computer counted only 10 of them and
put the library at 4,284 pages. So each count is kept in INDEX_DIR, and the next estimate opens only the PDFs it has
no count for (#169). The middle page of some of the PDFs then gives the
text per page, counted in tokens with the embedding model's own tokenizer: one page from each of many PDFs comes
closer than a few pages from fewer, since PDFs differ more than their pages do. (Scaling the PDFs not read by their
file size was tried on the same library and was no closer, since some are mostly pictures.) Pictures are not
counted in the PDFs: they are guessed from a typical page, as for the question estimate.
"""

import contextlib
import json
import math
import os
import random
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import anyio
import litellm
import pypdf
import tiktoken
from paperqa.prompts import citation_prompt
from paperqa.settings import MultimodalOptions

from pdf_research_assistant import estimate, identical_pdfs, local_llm, paper_list

# How long the PDFs are read for before the estimate makes do with those read so far, and how long the page
# waits at most when one PDF is slow to open, such as one a synced drive must fetch first. Tried against every
# page of a library of 120 PDFs (27 Nov 2026), by replaying the time each PDF took to open and each page took to
# read: 2 seconds, with 3 pages read from each PDF, left the tokens more than twice out in 15% of samples when the
# PDFs had been opened before and 37% when they had not; 5 seconds, with one page from each PDF, in none and 6%.
SAMPLE_SECONDS = 5.0
SAMPLE_WAIT_SECONDS = 7.0
# The share of that time spent opening PDFs to count their pages, before any text is read.
COUNTING_SHARE = 0.6
# Pages read from each PDF to measure how much text its pages hold.
PAGES_READ_PER_PDF = 1
# The tokenizer of OpenAI's embedding models, used for a model tiktoken does not know.
FALLBACK_ENCODING = "cl100k_base"
# PaperQA reads a PDF's citation from the first passage of its first three pages.
CITATION_PAGES = 3
# The citation PaperQA asks for is one line; reading it back as JSON is a short prompt and a short reply.
CITATION_OUTPUT_TOKENS = 60
STRUCTURED_CITATION_INPUT_TOKENS = 150
# PaperQA asks for "a detailed description" of each picture. A guess until it is measured.
ENRICHMENT_OUTPUT_TOKENS = 250
# Timed on a rebuild of 30 PDFs on a synced drive (19 Dec 2026, #260, text only, a citation call each, on a quiet
# computer just restarted), from the time each PDF's entry was saved in the index: 26 seconds from starting the
# rebuild process to its first PDF, loading PaperQA and LiteLLM and making this estimate, and 2 to save and close
# the index. Rounded up. The 80 seconds used before (27 Nov 2026) included LiteLLM fetching its price list.
START_AND_FINISH_SECONDS = 30
# Besides opening it and the citation call, each PDF takes PDF_SECONDS, and PAGE_SECONDS for each of its pages:
# PaperQA reading it, its calls to the embedding model, and saving it to the index. Fitted to the same rebuild: the
# 29 gaps between one PDF's entry and the next took 3.1 seconds on average (1.4 to 6.2), and a straight line through
# them gives 2.48 seconds a PDF and 0.031 a page; less 1.38 for the citation call and 0.05 for opening the PDF
# (as this estimate's sample timed it), that leaves about 1 second a PDF. The line fits loosely (correlation 0.5),
# so the pages are a rough share. Pages are not timed from the estimate's own sample: reading one page took the
# estimate 0.02 to 0.75 seconds (about 0.15 a page on average, on a library of 117 PDFs), 3 to 6 times PaperQA's
# rate reading whole PDFs, and changed from one estimate to the next. The 4.5 seconds a PDF fitted before (27 Nov
# 2026) included LiteLLM fetching its price list once for every PDF, which on some networks took 20 seconds and made
# a rebuild 3 times longer than estimated (#260). A busy computer takes longer.
PDF_SECONDS = 1.0
PAGE_SECONDS = 0.03

# The file in INDEX_DIR, beside rebuild.log, that keeps each PDF's page count for the next estimate.
PAGE_COUNTS_NAME = "page_counts.json"
# The file beside it that keeps the hash of each PDF compared with others of its size (#204).
PDF_HASHES_NAME = "pdf_hashes.json"
# Windows locks that file for a moment after it is replaced (by another save, or the virus scanner checking the new
# file), so reading it and moving a save into place are tried this often, pausing a little longer each time, up to
# half a second in all (#182).
SAVE_ATTEMPTS = 5
SAVE_RETRY_PAUSE_SECONDS = 0.05

NOTHING_TO_INDEX_NOTE = (
    "No PDF needs indexing, so nothing is sent to the embedding model and the rebuild costs nothing"
)
LOCAL_NOTE = "no cost, as the model runs on your computer"
LOCAL_TIME_NOTE = "time not estimated, as it depends on your computer"
PICTURE_GUESS_NOTE = (
    f"This part is a guess: the pictures are counted from a typical page ({estimate.PICTURES_PER_PAGE} per page), "
    "not from these PDFs"
)
WHOLE_PAGE_NOTE = "Pictures are of whole pages, so every page is one picture"


@dataclass(frozen=True)
class PdfReading:
    pages: int
    open_seconds: float
    # Worked out for the whole PDF from the pages read; None until some of its text has been read.
    characters: int | None = None
    tokens: int | None = None
    # The page count was kept from an earlier estimate and the PDF was not opened, so its open time is not known.
    kept: bool = False

    @property
    def text_read(self) -> bool:
        return self.characters is not None and self.pages > 0


@dataclass(frozen=True)
class RebuildEstimate:
    pdfs: int
    # How many of them were read; the rest are assumed to be like them.
    read: int
    pages: int
    embedding_model: str
    embedding_tokens: int
    # None when the price is not known.
    embedding_cost: float | None
    citation_pdfs: int
    citation_model: str
    citation_cost: float | None
    # None when images and tables are not enriched.
    enrichment_model: str | None
    pictures: int
    enrichment_cost: float | None
    # None when no PDF could be read, or when a local model does part of the work: the times were measured with OpenAI.
    seconds: float | None
    whole_page: bool = False
    local: bool = False
    # Calls to the answer model for each citation read: 2 with PaperQA's use_doc_details on, 1 with it off.
    citation_calls: int = 2
    # How many of those read had their page count kept from an earlier estimate, and were not opened.
    kept: int = 0
    # Tokens sent and received in all to read the citations and to describe the pictures, for comparing with the
    # usage the responses report after the rebuild (#172). The embedding tokens are embedding_tokens.
    citation_tokens: int = 0
    enrichment_tokens: int = 0
    # Whether a local model embeds the passages, whether one describes the pictures, and whether any local model
    # does part of this rebuild. `local` is the answer model, which reads the citations.
    local_embedding: bool = False
    local_pictures: bool = False
    local_time: bool = False
    # The copies among all the PDFs in scope, indexed or not; None when they were not compared (#204).
    identical: identical_pdfs.IdenticalPdfs | None = None

    @property
    def total_cost(self) -> float | None:
        parts = (self.embedding_cost, self.citation_cost, self.enrichment_cost)
        return None if None in parts else sum(parts)

    @property
    def paid(self) -> bool:
        """Whether the rebuild can cost anything: OpenAI embeds the PDFs, or a cost is expected or not known."""
        return not self.local_embedding or self.total_cost != 0


def pages_to_read(pages: int, count: int = PAGES_READ_PER_PDF) -> list[int]:
    """Return the pages to read from a PDF: all of a short one, or the middle one or a few spread through it."""
    if pages <= count:
        return list(range(pages))
    return [pages * (number + 1) // (count + 1) for number in range(count)]


def estimate_tokens(text: str) -> int:
    """Count a text's tokens roughly, from its length."""
    return len(text) // estimate.CHARACTERS_PER_TOKEN


def token_counter(model: str) -> Callable[[str], int]:
    """Return a counter of the tokens a text makes for this embedding model, with OpenAI's usual tokenizer for a
    model tiktoken does not know. tiktoken reads its tokenizers from the copies LiteLLM ships, so this needs no
    download."""
    try:
        encoding = tiktoken.encoding_for_model(model.split("/")[-1])
    except KeyError:
        encoding = tiktoken.get_encoding(FALLBACK_ENCODING)
    return lambda text: len(encoding.encode(text, disallowed_special=()))


def count_pages(reader) -> int:
    """Return a PDF's page count as the PDF records it, which is quicker than listing its pages, or list them."""
    try:
        return int(reader.trailer["/Root"]["/Pages"]["/Count"])
    except Exception:
        return len(reader.pages)


def open_and_count(path: Path, open_pdf: Callable = pypdf.PdfReader, clock: Callable[[], float] = time.perf_counter):
    """Open a PDF and count its pages; return the reader too, or None for a PDF that cannot be opened.

    PaperQA cannot index a PDF that cannot be opened either, so it costs nothing and counts as no pages.
    """
    start = clock()
    try:
        reader = open_pdf(path)
        pages = count_pages(reader)
    except Exception:
        return None, PdfReading(pages=0, open_seconds=clock() - start)
    return reader, PdfReading(pages=pages, open_seconds=clock() - start)


def read_text(
    reader,
    reading: PdfReading,
    clock: Callable[[], float] = time.perf_counter,
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> PdfReading:
    """Work out a PDF's text length and tokens from some of its pages."""
    chosen = pages_to_read(reading.pages)
    start = clock()
    # pypdf lists a PDF's pages the first time one is read, once for the whole PDF, which takes about a second for
    # a long book; that is part of opening it, not of reading each page.
    try:
        len(reader.pages)
    except Exception:
        pass
    listed = clock()
    characters = tokens = 0
    for number in chosen:
        try:
            text = reader.pages[number].extract_text() or ""
        except Exception:
            continue
        characters += len(text)
        tokens += count_tokens(text)
    return replace(
        reading,
        open_seconds=reading.open_seconds + listed - start,
        characters=round(characters / len(chosen) * reading.pages),
        tokens=round(tokens / len(chosen) * reading.pages),
    )


def spread_order(paths: list[Path]) -> list[Path]:
    """Return the PDFs in a mixed order that is the same every time, so a sample comes from the whole library."""
    mixed = sorted(paths)
    random.Random(0).shuffle(mixed)
    return mixed


def while_locked(action: Callable):
    """Return what `action` returns, trying it again after a short pause while it fails as a locked file does.

    A missing file is not waited for, and the last try's error is raised.
    """
    for attempt in range(1, SAVE_ATTEMPTS + 1):
        try:
            return action()
        except FileNotFoundError:
            raise
        except OSError:
            if attempt == SAVE_ATTEMPTS:
                raise
            time.sleep(SAVE_RETRY_PAUSE_SECONDS * attempt)


class PageCounts:
    """The page count of each PDF an estimate has counted, kept in `INDEX_DIR` for the estimates after it.

    Each is kept by the PDF's path under the PDF folder, with its size and modification time, so a PDF that has
    changed or been replaced is counted again. A missing or unreadable file counts as empty, and one that cannot be
    written is left as it is: the counts only save time.
    """

    # What is kept for each PDF: its name in the file, and its type.
    VALUE_NAME = "pages"
    VALUE_TYPE: type = int

    def __init__(self, file: Path | None = None, paper_dir: Path = Path("."), entries: dict | None = None):
        self.file = file
        self.paper_dir = Path(paper_dir)
        self.entries = entries if entries is not None else {}
        # The PDFs counted since loading, the only counts a save writes over the file's.
        self.counted: set[str] = set()
        # The size and modification time of each file, from one listing of each folder.
        self.listed: dict[Path, dict[str, os.stat_result]] = {}

    @classmethod
    def load(cls, file: Path, paper_dir: Path) -> "PageCounts":
        try:
            entries = json.loads(Path(file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries = {}
        return cls(file, paper_dir, entries if isinstance(entries, dict) else {})

    def key(self, path: Path) -> str:
        try:
            return Path(path).relative_to(self.paper_dir).as_posix()
        except ValueError:
            return Path(path).as_posix()

    def stat(self, path: Path) -> os.stat_result:
        """Return a PDF's size and modification time, as its folder listed them when first asked.

        Asking for each PDF on its own took 15 seconds for a library of 120 on a synced drive (28 Nov 2026), and
        listing their 16 folders 1.2 seconds. A folder that cannot be listed is asked PDF by PDF.
        """
        path = Path(path)
        if path.parent not in self.listed:
            try:
                with os.scandir(path.parent) as entries:
                    self.listed[path.parent] = {entry.name: entry.stat() for entry in entries}
            except OSError:
                self.listed[path.parent] = {}
        found = self.listed[path.parent].get(path.name)
        return found if found is not None else path.stat()

    def get(self, path: Path):
        """Return the kept count of an unchanged PDF, or None."""
        entry = self.entries.get(self.key(path))
        try:
            stat = self.stat(path)
            if (entry["size"], entry["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns) and isinstance(
                entry[self.VALUE_NAME], self.VALUE_TYPE
            ):
                return entry[self.VALUE_NAME]
        except (OSError, TypeError, KeyError):
            pass
        return None

    def put(self, path: Path, value) -> None:
        try:
            stat = self.stat(path)
        except OSError:
            return
        key = self.key(path)
        self.entries[key] = {self.VALUE_NAME: value, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        self.counted.add(key)

    def save(self) -> None:
        """Add the new counts to the file, keeping those another estimate has added to it meanwhile."""
        if self.file is None:
            return
        try:
            entries = json.loads(while_locked(lambda: self.file.read_text(encoding="utf-8")))
        except FileNotFoundError:
            entries = {}
        except OSError:
            # Still locked after the last try: this estimate's counts are saved with its next one, rather than
            # writing over the others'.
            return
        except ValueError:
            entries = {}
        entries = entries if isinstance(entries, dict) else {}
        entries.update({key: self.entries[key] for key in self.counted})
        # Named for this estimate, as two can run at once: the app's and a rebuild's from a terminal.
        partial = self.file.with_name(f"{self.file.name}.{os.getpid()}.{threading.get_ident()}.partial")
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            # Written whole and then moved into place, so an estimate never reads a half-written file.
            partial.write_text(json.dumps(entries, indent=1, sort_keys=True), encoding="utf-8")
            while_locked(lambda: os.replace(partial, self.file))
        except OSError:
            with contextlib.suppress(OSError):
                partial.unlink(missing_ok=True)


class PdfHashes(PageCounts):
    """The hash of each PDF compared with others of its size, kept in the same way as the page counts."""

    VALUE_NAME = "sha256"
    VALUE_TYPE = str


def page_counts_file(settings: object) -> Path:
    """Return where the page counts are kept: beside the rebuild log, in the folder PaperQA keeps its indexes in."""
    return Path(settings.agent.index.index_directory) / PAGE_COUNTS_NAME


def read_sample(
    paths: list[Path],
    readings: list[PdfReading],
    seconds: float = SAMPLE_SECONDS,
    clock: Callable[[], float] = time.perf_counter,
    open_pdf: Callable = pypdf.PdfReader,
    order: Callable[[list[Path]], list[Path]] = spread_order,
    count_tokens: Callable[[str], int] = estimate_tokens,
    counts: PageCounts | None = None,
) -> None:
    """Count the pages of PDFs into readings, then read some of their text, until the time is up.

    The page counts kept from earlier estimates are taken first, without opening those PDFs, so the time goes on
    the PDFs with no kept count, and then on reading text, first from the PDFs already open. At least one PDF is
    counted or read. Readings are added and then completed in place, so what is in the list can be used at any
    moment. Each new count is kept as soon as it is made; with a file to keep them in, the PDFs left uncounted are
    counted afterwards, for next time.
    """
    counts = counts if counts is not None else PageCounts()
    start = clock()
    opened, unopened, uncounted = [], [], []
    # The kept counts first, as they are in hand at once, while a PDF a synced drive must fetch can take seconds.
    to_count = []
    for path in order(list(paths)):
        pages = counts.get(path)
        if pages is None:
            to_count.append(path)
            continue
        readings.append(PdfReading(pages=pages, open_seconds=0.0, kept=True))
        if pages:
            unopened.append((len(readings) - 1, None, path))
    for path in to_count:
        if readings and clock() >= start + seconds * COUNTING_SHARE:
            uncounted.append(path)
            continue
        reader, reading = open_and_count(path, open_pdf, clock)
        readings.append(reading)
        if reading.pages:
            # Kept straight away: a PDF a synced drive must fetch can take seconds, and the page may move on first.
            counts.put(path, reading.pages)
            counts.save()
            opened.append((len(readings) - 1, reader, path))
    for number, (index, reader, path) in enumerate(opened + unopened):
        if number and clock() >= start + seconds:
            break
        if reader is None:
            reader, reading = open_and_count(path, open_pdf, clock)
            readings[index] = reading
            if not reading.pages:
                continue
            counts.put(path, reading.pages)
            counts.save()
        readings[index] = read_text(reader, readings[index], clock, count_tokens)
    if counts.file is None:
        return
    for path in uncounted:
        # Another estimate counting at the same time may have counted it already.
        if PageCounts.load(counts.file, counts.paper_dir).get(path) is not None:
            continue
        reader, reading = open_and_count(path, open_pdf, clock)
        if reading.pages:
            counts.put(path, reading.pages)
            counts.save()


def read_sample_in_time(
    paths: list[Path],
    seconds: float = SAMPLE_SECONDS,
    wait: float = SAMPLE_WAIT_SECONDS,
    open_pdf: Callable = pypdf.PdfReader,
    order: Callable[[list[Path]], list[Path]] = spread_order,
    count_tokens: Callable[[str], int] = estimate_tokens,
    counts: PageCounts | None = None,
) -> list[PdfReading]:
    """Read a sample of the PDFs, and return what was read by the time the wait is over.

    A PDF that is slow to open cannot be cut short, so the reading goes on in the background and is not waited for.
    """
    readings: list[PdfReading] = []
    worker = threading.Thread(
        target=read_sample,
        args=(paths, readings, seconds),
        kwargs={"open_pdf": open_pdf, "order": order, "count_tokens": count_tokens, "counts": counts},
        daemon=True,
    )
    worker.start()
    worker.join(wait)
    return list(readings)


def embedding_price(model: str) -> float | None:
    """Return LiteLLM's price for each token sent to an embedding model, or None if it has none."""
    return (litellm.model_cost.get(model) or {}).get("input_cost_per_token")


def embedded_characters(settings: object, characters: int) -> int:
    """Return how many characters of a PDF go to the embedding model: its text, with each passage's overlap."""
    if not characters:
        return 0
    chunk_chars = settings.parsing.reader_config["chunk_chars"]
    overlap = settings.parsing.reader_config["overlap"]
    passages = math.ceil(max(characters - overlap, 1) / (chunk_chars - overlap))
    # Each passage after the first repeats the end of the one before.
    return characters + (passages - 1) * overlap


def citation_input_tokens(first_passage_tokens: float) -> int:
    """Return the tokens sent to read one PDF's citation: the prompt and the PDF's first passage."""
    return estimate.count_prompt_tokens(citation_prompt) + round(first_passage_tokens)


def enrichment_input_tokens(settings: object, characters_per_page: float, pages_per_pdf: float) -> int:
    """Return the tokens sent to describe one picture: the picture, the prompt and the text of the pages near it.

    The pages near it stop at the ends of the PDF, so a short PDF sends fewer of them.
    """
    radius = settings.parsing.enrichment_page_radius
    pages = pages_per_pdf if radius == -1 else min(2 * radius + 1, pages_per_pdf)
    width, height = estimate.picture_pixels(settings)
    return (
        estimate.count_picture_tokens(settings.parsing.enrichment_llm, width, height)
        + estimate.count_prompt_tokens(settings.parsing.enrichment_prompt)
        + round(pages * characters_per_page) // estimate.CHARACTERS_PER_TOKEN
    )


def citation_tokens(settings: object, pdfs: int, first_passage_tokens: float) -> int:
    """Return the tokens sent and received to read these PDFs' citations, a local model's included."""
    read = citation_input_tokens(first_passage_tokens) + CITATION_OUTPUT_TOKENS
    structure = STRUCTURED_CITATION_INPUT_TOKENS + CITATION_OUTPUT_TOKENS if settings.parsing.use_doc_details else 0
    return pdfs * (read + structure)


def citation_cost(settings: object, pdfs: int, local: bool, first_passage_tokens: float) -> float | None:
    """Return the cost of reading these PDFs' citations, whose first passages hold this many tokens on average."""
    if not pdfs or local:
        return 0.0
    read = estimate.call_cost(settings.llm, citation_input_tokens(first_passage_tokens), CITATION_OUTPUT_TOKENS)
    structure = (
        estimate.call_cost(settings.llm, STRUCTURED_CITATION_INPUT_TOKENS, CITATION_OUTPUT_TOKENS)
        if settings.parsing.use_doc_details
        else 0.0
    )
    if read is None or structure is None:
        return None
    return pdfs * (read + structure)


def estimate_rebuild(
    settings: object,
    readings: list[PdfReading],
    pdfs: int,
    citation_pdfs: int,
    local: bool = False,
) -> RebuildEstimate:
    """Estimate a rebuild that indexes this many PDFs, from readings of some of them. Makes no API calls.

    citation_pdfs counts the PDFs the paper list gives no citation for; local says the answer model is local.
    """
    enrich = MultimodalOptions.from_value(settings.parsing.multimodal).should_parse_and_enrich_media[1]
    whole_page = enrich and settings.parsing.reader_config.get("full_page", False)
    local_embedding = local_llm.is_local(settings.embedding_config)
    local_pictures = enrich and local_llm.is_local(settings.parsing.enrichment_llm_config)
    local_time = local_embedding or local_pictures or bool(local and citation_pdfs)
    empty = dict(
        pdfs=pdfs,
        read=len(readings),
        embedding_model=settings.embedding,
        citation_pdfs=citation_pdfs,
        citation_model=settings.llm,
        citation_calls=2 if settings.parsing.use_doc_details else 1,
        kept=sum(1 for reading in readings if reading.kept),
        enrichment_model=settings.parsing.enrichment_llm if enrich else None,
        whole_page=whole_page,
        local=local,
        local_embedding=local_embedding,
        local_pictures=local_pictures,
        local_time=local_time,
    )
    if not pdfs:
        zero = dict(embedding_cost=0.0, citation_cost=0.0, enrichment_cost=0.0, seconds=0.0)
        return RebuildEstimate(**empty, **zero, pages=0, embedding_tokens=0, pictures=0)
    if not readings:
        unknown = dict(
            embedding_cost=0.0 if local_embedding else None,
            citation_cost=0.0 if local or not citation_pdfs else None,
            enrichment_cost=0.0 if local_pictures or not enrich else None,
            seconds=None,
        )
        return RebuildEstimate(**empty, **unknown, pages=0, embedding_tokens=0, pictures=0)

    scale = pdfs / len(readings)
    pages = sum(reading.pages for reading in readings) * scale
    # The PDFs whose pages were counted but whose text was not read are taken to hold as much text per page as
    # those that were read.
    text_read = [reading for reading in readings if reading.text_read]
    pages_read = sum(reading.pages for reading in text_read)
    characters_per_page = sum(reading.characters for reading in text_read) / pages_read if pages_read else 0
    pdf_characters = [
        reading.characters if reading.text_read else round(reading.pages * characters_per_page)
        for reading in readings
    ]
    characters = sum(pdf_characters) * scale
    # Tokens per character, as counted in the text read with the embedding model's tokenizer.
    counted = [reading for reading in text_read if reading.tokens is not None and reading.characters]
    tokens_per_character = (
        sum(reading.tokens for reading in counted) / sum(reading.characters for reading in counted)
        if counted
        else 1 / estimate.CHARACTERS_PER_TOKEN
    )
    embedding_tokens = (
        sum(embedded_characters(settings, count) for count in pdf_characters) * scale * tokens_per_character
    )
    price = 0.0 if local_embedding else embedding_price(settings.embedding)
    embedding_cost = None if price is None else round(embedding_tokens) * price

    # The citation is read from the first passage of the first three pages, so a short PDF is sent whole.
    chunk_chars = settings.parsing.reader_config["chunk_chars"]
    first_passage = (
        sum(
            min(chunk_chars, count / reading.pages * min(reading.pages, CITATION_PAGES))
            for reading, count in zip(readings, pdf_characters)
            if reading.pages
        )
        / len(readings)
        * tokens_per_character
    )

    # A PDF whose count was kept was not opened, so it is taken to open as quickly as those that were.
    measured = [reading.open_seconds for reading in readings if not reading.kept]
    kept_open_seconds = sum(measured) / len(measured) if measured else 0.0
    seconds = (
        sum(kept_open_seconds if reading.kept else reading.open_seconds for reading in readings) * scale
        + pages * PAGE_SECONDS
        + pdfs * PDF_SECONDS
        + citation_pdfs * empty["citation_calls"] * estimate.call_seconds(CITATION_OUTPUT_TOKENS)
    )

    pictures = 0.0
    enrichment_cost = 0.0
    enrichment_tokens = 0.0
    if enrich:
        pictures = pages * estimate.pictures_per_page(settings)
        input_tokens = enrichment_input_tokens(settings, characters / pages if pages else 0, pages / pdfs)
        per_call = (
            0.0
            if local_pictures
            else estimate.call_cost(settings.parsing.enrichment_llm, input_tokens, ENRICHMENT_OUTPUT_TOKENS)
        )
        enrichment_cost = None if per_call is None else pictures * per_call
        enrichment_tokens = pictures * (input_tokens + ENRICHMENT_OUTPUT_TOKENS)
        # PaperQA describes a PDF's pictures all at once.
        seconds += pdfs * estimate.call_seconds(ENRICHMENT_OUTPUT_TOKENS)

    return RebuildEstimate(
        **empty,
        pages=round(pages),
        embedding_tokens=round(embedding_tokens),
        embedding_cost=embedding_cost,
        citation_cost=citation_cost(settings, citation_pdfs, local, first_passage),
        citation_tokens=citation_tokens(settings, citation_pdfs, first_passage),
        enrichment_tokens=round(enrichment_tokens),
        pictures=round(pictures),
        enrichment_cost=enrichment_cost,
        # PaperQA indexes this many PDFs side by side.
        seconds=None
        if local_time
        else seconds / max(settings.agent.index.concurrency, 1) + START_AND_FINISH_SECONDS,
    )


def citation_pdfs(settings: object, paper_dir: Path, files: list[str]) -> int:
    """Return how many of these PDFs, as paths under the PDF folder, the paper list gives PaperQA no citation for.

    PaperQA reads the paper list it is given (`agent.index.manifest_file`) through paper_list.read_for_paperqa,
    which gives it only the rows with a citation, keyed by each path as the computer writes it (#160). It looks each
    PDF up by that path, then by its full path. A PDF it finds takes its citation from the row, so only the others
    have their citation read.
    """
    if not files:
        return 0
    location = manifest_location(settings)
    manifest = anyio.run(paper_list.read_for_paperqa, location) if location else {}
    absolute = Path(paper_dir).absolute()
    return sum(1 for file in files if not (manifest.get(str(Path(file))) or manifest.get(str(absolute / file))))


def manifest_location(settings: object) -> Path | None:
    """Return the paper list PaperQA reads, as its IndexSettings.finalize_manifest_file finds it: the file named, or
    the same name in the PDF folder when that does not exist; None without a paper list."""
    named = settings.agent.index.manifest_file
    if not named:
        return None
    path = Path(named)
    return path if path.exists() else Path(settings.agent.index.paper_directory) / path


def estimate_files(
    settings: object,
    paper_dir: Path,
    files: list[str],
    local: bool = False,
    in_scope: Iterable[str] | None = None,
) -> RebuildEstimate:
    """Estimate indexing these PDFs, as paths under the PDF folder.

    Given all the PDFs in scope, find the identical ones among them too. They are compared while the sample is read,
    so the page still waits no longer than SAMPLE_WAIT_SECONDS in all.
    """
    start = time.perf_counter()
    comparison = None
    if in_scope is not None:
        hashes = PdfHashes.load(page_counts_file(settings).with_name(PDF_HASHES_NAME), paper_dir)
        comparison = identical_pdfs.Comparison(paper_dir, in_scope, files, hashes).start()
    paths = [Path(paper_dir) / file for file in files]
    readings = (
        read_sample_in_time(
            paths,
            count_tokens=token_counter(settings.embedding),
            counts=PageCounts.load(page_counts_file(settings), paper_dir),
        )
        if files
        else []
    )
    result = estimate_rebuild(settings, readings, len(files), citation_pdfs(settings, paper_dir, files), local)
    if comparison is None:
        return result
    wait = max(start + SAMPLE_WAIT_SECONDS - time.perf_counter(), 0.0)
    return replace(result, identical=comparison.result(wait))


def describe_cost(cost: float | None) -> str:
    if cost is None:
        return "cost not known"
    if cost == 0:
        return "nothing"
    if cost < 0.01:
        return "less than 1 cent"
    if cost < 1:
        return f"about {math.ceil(cost * 100)} cents"
    return f"about ${cost:.2f}"


def describe_time(seconds: float | None) -> str:
    if seconds is None:
        return "time not known"
    if seconds < 60:
        return "under a minute"
    if seconds < 3600:
        return f"about {math.ceil(seconds / 60)} minutes"
    return f"about {seconds / 3600:.1f} hours"


def describe_sample(read: int, pdfs: int, kept: int = 0) -> str:
    if read < pdfs:
        return (
            f"Worked out from {read} of the {pdfs} PDFs, counting their pages and reading a page of some, "
            "because reading them all would hold up the page. The rest are assumed to be like them"
        )
    if kept:
        return (
            f"Worked out from the page counts of all {pdfs} PDFs, {kept} of them kept from earlier estimates, "
            "and a page read from some"
        )
    return f"Worked out from all {pdfs} PDFs, counting their pages and reading a page of some"


def describe(result: RebuildEstimate) -> list[str]:
    """Explain the estimate in plain words, one line per part."""
    if not result.pdfs:
        return [NOTHING_TO_INDEX_NOTE]
    enrichment = (
        f"Images and tables are on with enrichment, so the model `{result.enrichment_model}` is also "
        f"{'asked' if result.local_pictures else 'paid'} to "
        "describe every image and table"
    )
    if not result.read:
        lines = [
            f"Each PDF that is indexed is read, split into passages and sent to the embedding model "
            f"`{result.embedding_model}`{f': {LOCAL_NOTE}' if result.local_embedding else ', which costs money'}. "
            f"None of the {result.pdfs} PDFs could be read quickly enough to estimate how much"
        ]
        return lines + [enrichment] if result.enrichment_model else lines
    lines = [
        f"{result.pdfs} PDFs will be indexed: about {result.pages:,} pages, sent to the embedding model "
        f"`{result.embedding_model}` as about {result.embedding_tokens:,} tokens. Embeddings: "
        f"{LOCAL_NOTE if result.local_embedding else describe_cost(result.embedding_cost)}"
    ]
    if result.citation_pdfs:
        one = result.citation_pdfs == 1
        cost = LOCAL_NOTE if result.local else describe_cost(result.citation_cost)
        lines.append(
            f"The paper list gives no citation for {result.citation_pdfs} of these PDFs, so "
            f"`{result.citation_model}` is asked {'twice' if result.citation_calls == 2 else 'once'} for "
            f"{'it' if one else 'each'} to read its citation: {cost}"
        )
    if result.enrichment_model:
        lines.append(
            f"{enrichment}: about {result.pictures:,} pictures, one call each: "
            f"{LOCAL_NOTE if result.local_pictures else describe_cost(result.enrichment_cost)}. "
            f"{WHOLE_PAGE_NOTE if result.whole_page else PICTURE_GUESS_NOTE}"
        )
    time_note = LOCAL_TIME_NOTE if result.local_time else describe_time(result.seconds)
    lines.append(f"Rough total: {describe_cost(result.total_cost)}, {time_note}")
    lines.append(describe_sample(result.read, result.pdfs, result.kept))
    return lines
