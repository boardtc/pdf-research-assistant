"""Find the PDFs of a library that are byte-identical copies of one another, before a rebuild pays for them (#204).

PaperQA keys its index by path (`files.zip`), so the same PDF in two folders is read, embedded and paid for twice.

The PDF folder can be on a synced drive that fetches a file when it is read, so as little as possible is read.
Identical files have the same size, which a folder's listing gives without opening anything, so only PDFs that share
their size with another are read, and the hash of each is kept, so an unchanged PDF is never read again. Measured on
four libraries of 123 to 182 PDFs on a synced drive (16 Dec 2026), 4 to 24 PDFs of each shared a size. Reading them
took 0.1 to 6.8 seconds the first time, depending on whether the drive had fetched them.

The comparison runs in the background while the estimate reads its sample, and within the same time limit. The PDFs
not read by then are finished afterwards, for the next estimate, and are said not to have been compared.
"""

import hashlib
import threading
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

TO_INDEX_LABEL = "To be indexed by this rebuild"
INDEXED_LABEL = "Already in the index"
PAPER_LIST_ADVICE = (
    "To index each paper once, keep one of its rows in the paper list and take the others out."
)
FOLDER_ADVICE = (
    "To index each paper once, keep one copy in the PDF folder and move the others somewhere else."
)
KEEP_INDEXED_NOTE = "If one copy is already in the index, keep that one, so you don't pay for another."
INDEXED_LEFT_OUT_NOTE = "An indexed copy that you leave out is removed from the index by the next rebuild."
NEVER_MOVED_NOTE = "The app never moves or deletes PDFs."
SIZES_NOT_READ_NOTE = (
    "The PDFs were not checked for identical copies, because listing them took too long. The "
    "check carries on in the background, for the next estimate."
)


@dataclass(frozen=True)
class IdenticalGroup:
    """PDFs with the same content, as paths under the PDF folder."""

    indexed: tuple[str, ...]
    to_index: tuple[str, ...]

    @property
    def copies(self) -> int:
        """How many of them are copies: all but one."""
        return len(self.indexed) + len(self.to_index) - 1

    @property
    def paid(self) -> int:
        """How many copies the rebuild would pay for needlessly: one is needed when none is in the index yet."""
        return min(len(self.to_index), self.copies)


@dataclass(frozen=True)
class IdenticalPdfs:
    groups: tuple[IdenticalGroup, ...] = ()
    # PDFs that share a size with another and were not read in time; None when not even the sizes were.
    left: int | None = 0
    unreadable: int = 0

    @property
    def copies(self) -> int:
        return sum(group.copies for group in self.groups)

    @property
    def paid(self) -> int:
        return sum(group.paid for group in self.groups)


def hash_file(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Comparison:
    """A comparison of these PDFs, as paths under the PDF folder, whose result so far can be asked for at any time.

    `kept` gives each PDF's size and modification time, and holds the hashes kept from earlier comparisons.
    """

    def __init__(
        self,
        paper_dir: Path,
        files: Iterable[str],
        to_index: Collection[str],
        kept,
        read: Callable[[Path], str] = hash_file,
    ):
        self.paper_dir = Path(paper_dir)
        self.files = sorted(files)
        self.to_index = set(to_index)
        self.kept = kept
        self.read = read
        # The PDFs that share a size with another, once the sizes are known.
        self.same_size: list[str] | None = None
        self.hashes: dict[str, str] = {}
        self.unreadable: set[str] = set()
        self.gone: set[str] = set()
        self.thread: threading.Thread | None = None

    def start(self) -> "Comparison":
        # A daemon, as a PDF that is slow to read cannot be cut short and must not keep the process running.
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self) -> None:
        self.same_size = self.find_same_size()
        # The kept hashes first, as they are in hand at once.
        to_read = []
        for file in self.same_size:
            kept = self.kept.get(self.paper_dir / file)
            if kept is None:
                to_read.append(file)
            else:
                self.hashes[file] = kept
        for file in to_read:
            path = self.paper_dir / file
            try:
                value = self.read(path)
            except OSError as error:
                self.leave_out(file, error)
                continue
            self.hashes[file] = value
            # Kept straight away, as the next PDF may take long to fetch and the process may end first.
            self.kept.put(path, value)
            self.kept.save()

    def leave_out(self, file: str, error: OSError) -> None:
        """Leave out a PDF that could not be read. One no longer there is not a PDF of the library any more."""
        (self.gone if isinstance(error, FileNotFoundError) else self.unreadable).add(file)

    def find_same_size(self) -> list[str]:
        """Return the PDFs that share a size with another, those that could match a PDF to index first, then the
        smallest, so that the time goes on what the rebuild would pay for and on as many PDFs as possible."""
        sizes: dict[int, list[str]] = {}
        for file in self.files:
            try:
                size = self.kept.stat(self.paper_dir / file).st_size
            except OSError as error:
                self.leave_out(file, error)
                continue
            # An empty file cannot be indexed, so a copy of one costs nothing.
            if size:
                sizes.setdefault(size, []).append(file)
        shared = [(size, files) for size, files in sizes.items() if len(files) > 1]
        shared.sort(key=lambda item: (self.to_index.isdisjoint(item[1]), item[0]))
        return [file for _size, files in shared for file in files]

    def result(self, wait: float = 0.0) -> IdenticalPdfs:
        """Return what is known after waiting this many seconds at most for the comparison to end."""
        if self.thread is not None:
            self.thread.join(wait)
        if self.same_size is None:
            return IdenticalPdfs(left=None)
        # Copied first, since the comparison may still be adding to them.
        hashes, unreadable, gone = dict(self.hashes), set(self.unreadable), set(self.gone)
        by_hash: dict[str, list[str]] = {}
        for file in sorted(hashes):
            by_hash.setdefault(hashes[file], []).append(file)
        groups = [
            IdenticalGroup(
                indexed=tuple(file for file in files if file not in self.to_index),
                to_index=tuple(file for file in files if file in self.to_index),
            )
            for files in by_hash.values()
            if len(files) > 1
        ]
        groups.sort(key=lambda group: not group.paid)
        left = [file for file in self.same_size if file not in hashes and file not in unreadable | gone]
        return IdenticalPdfs(groups=tuple(groups), left=len(left), unreadable=len(unreadable))


def count_pdfs(number: int) -> str:
    return "1 PDF" if number == 1 else f"{number} PDFs"


def describe_copies(result: IdenticalPdfs, paper_list: bool) -> str | None:
    """Say how many PDFs are copies, how many of them the rebuild would pay for and what to do, or None without any."""
    if not result.copies:
        return None
    if result.copies == 1:
        found = "1 PDF is an identical copy of another PDF in this library."
    else:
        found = f"{result.copies} PDFs are identical copies of other PDFs in this library."
    if result.paid:
        paid = (
            "PaperQA indexes every copy, so this rebuild would pay for "
            f"{result.paid} {'copy' if result.paid == 1 else 'copies'} you don't need."
        )
    else:
        paid = "Every copy is already in the index, so this rebuild doesn't pay for any of them."
    parts = [found, paid, PAPER_LIST_ADVICE if paper_list else FOLDER_ADVICE]
    if any(group.indexed and group.to_index for group in result.groups):
        parts.append(KEEP_INDEXED_NOTE)
    if any(group.indexed for group in result.groups):
        parts.append(INDEXED_LEFT_OUT_NOTE)
    return " ".join([*parts, NEVER_MOVED_NOTE])


def describe_not_compared(result: IdenticalPdfs) -> str | None:
    """Say which PDFs could not be compared, so that finding no copy is not taken to mean there is none."""
    if result.left is None:
        return SIZES_NOT_READ_NOTE
    reasons = []
    if result.left:
        reasons.append(
            f"{count_pdfs(result.left)} the same size as another {'was' if result.left == 1 else 'were'} not read in time"
        )
    if result.unreadable:
        reasons.append(f"{count_pdfs(result.unreadable)} could not be read")
    if not reasons:
        return None
    text = f"Not every PDF was compared: {', and '.join(reasons)}, so there may be more identical copies."
    if result.left:
        text += " The comparison carries on in the background, for the next estimate."
    return text


def shown_paths(files: Iterable[str]) -> list[str]:
    """Return these paths as this computer writes them, with backslashes on Windows."""
    return [str(Path(file)) for file in files]


def describe(result: IdenticalPdfs, paper_list: bool) -> list[str]:
    """Return the terminal's lines about identical PDFs: the warning, each group with its paths, and what was not
    compared. Empty when every PDF was compared and none is a copy."""
    lines = []
    copies = describe_copies(result, paper_list)
    if copies:
        lines.append(f"- {copies}")
    for number, group in enumerate(result.groups, start=1):
        lines.append(f"  Identical PDFs {number} of {len(result.groups)}:")
        for label, files in ((TO_INDEX_LABEL, group.to_index), (INDEXED_LABEL, group.indexed)):
            lines.extend(f"    {label}: {path}" for path in shown_paths(files))
    not_compared = describe_not_compared(result)
    if not_compared:
        lines.append(f"- {not_compared}")
    return lines
