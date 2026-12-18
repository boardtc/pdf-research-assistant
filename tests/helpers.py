"""Helpers shared by several test files. Fixtures go in conftest.py instead."""

import pickle
import zlib
from pathlib import Path


def write_files_zip(index_dir: Path, entries) -> None:
    """Write an index's file list (files.zip) the way PaperQA stores it, making the folder if needed."""
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "files.zip").write_bytes(zlib.compress(pickle.dumps(entries)))
