"""Two libraries in the real page (#198): fake indexes, real bootstrap and real Streamlit, nothing paid.

Each library's index is a files.zip written by hand in the folder PaperQA would use, so no PDF is read or indexed.
"""

import importlib
import pickle
import shutil
import sys
import uuid
import zlib
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "src" / "pdf_research_assistant" / "app.py"


def write_index(index_dir: Path, entries: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "files.zip").write_bytes(zlib.compress(pickle.dumps(entries)))


@pytest.fixture
def two_libraries(monkeypatch):
    """Library A is the .env setup with an index of one PDF; library B's PDFs sit two folders deep."""
    from pdf_research_assistant import libraries, query_client, saved_settings

    root = PROJECT_ROOT / "tests" / ".tmp" / str(uuid.uuid4())
    papers = root / "course a"
    papers.mkdir(parents=True)
    (papers / "a.pdf").write_bytes(b"%PDF-1.4")
    second = root / "course b"
    (second / "week 1" / "reading").mkdir(parents=True)
    for name in ("b1.pdf", "b2.pdf"):
        (second / "week 1" / "reading" / name).write_bytes(b"%PDF-1.4")
    monkeypatch.setenv("PAPER_DIR", str(papers))
    monkeypatch.setenv("INDEX_DIR", str(root / "index"))
    monkeypatch.setenv("MANIFEST_PATH", str(root / "manifest.csv"))
    monkeypatch.setattr(libraries, "LIBRARIES_PATH", root / "libraries.json")
    monkeypatch.setattr(saved_settings, "SETTINGS_PATH", root / "saved_settings.json")
    # No query process is started; switching must still throw away the spare one.
    monkeypatch.setattr(query_client, "prepare", mock.Mock())
    discard = mock.Mock()
    monkeypatch.setattr(query_client, "discard", discard)
    sys.modules.pop("pdf_research_assistant.bootstrap", None)
    bootstrap = importlib.import_module("pdf_research_assistant.bootstrap")
    first_index = bootstrap.get_active_index_dir(bootstrap.build_settings())
    write_index(first_index, {"a.pdf": "a1"})
    try:
        yield {"root": root, "second": second, "bootstrap": bootstrap, "first_index": first_index, "discard": discard}
    finally:
        sys.modules.pop("pdf_research_assistant.bootstrap", None)
        shutil.rmtree(root, ignore_errors=True)


def open_page():
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(APP_PATH), default_timeout=120)
    page.run()
    assert not page.exception
    return page


def texts(page) -> str:
    parts = [item.value for kind in ("caption", "warning", "info", "markdown", "error", "success") for item in getattr(page, kind)]
    return "\n".join(str(part) for part in parts)


def picker(page):
    return next(box for box in page.sidebar.selectbox if box.label == "Library")


def fake_estimate():
    from pdf_research_assistant.rebuild_estimate import RebuildEstimate

    return RebuildEstimate(
        pdfs=1, read=1, pages=1, embedding_model="text-embedding-3-small", embedding_tokens=100, embedding_cost=0.0,
        citation_pdfs=0, citation_model="gpt-4o-mini", citation_cost=0.0, enrichment_model=None, pictures=0,
        enrichment_cost=0.0, seconds=1.0,
    )


def add_library(page, name, folder):
    for label, value in (("Library name", name), ("PDF folder", str(folder))):
        next(box for box in page.sidebar.text_input if box.label == label).set_value(value)
    next(button for button in page.sidebar.button if button.label == "Add library").click()
    page.run()
    assert not page.exception


def test_first_start_shows_the_existing_index_as_the_only_library(two_libraries):
    page = open_page()

    assert picker(page).options == ["course a"]
    assert "Index available for 1 PDFs in the PDF folder." in texts(page)
    assert not (two_libraries["root"] / "libraries.json").exists()


def test_after_switching_the_page_shows_only_the_chosen_library(two_libraries):
    page = open_page()
    add_library(page, "Course B", two_libraries["second"])

    # A new library's index is empty until it is rebuilt, and the page says so.
    assert picker(page).value == "Course B"
    assert "Index not found" in texts(page)
    assert two_libraries["discard"].called
    second_index = two_libraries["bootstrap"].get_active_index_dir()
    assert second_index.parent == two_libraries["root"] / "index" / "libraries" / "Course B"

    write_index(second_index, {str(Path("week 1") / "reading" / "b1.pdf"): "b1"})
    page.run()
    shown = texts(page)
    assert "Index available for 1 PDFs in the PDF folder." in shown
    assert "1 PDF in the PDF folder is not in the index yet" in shown
    assert str(two_libraries["second"]) in shown

    with mock.patch(
        "pdf_research_assistant.rebuild_estimate.estimate_files", return_value=fake_estimate()
    ) as estimate:
        next(button for button in page.button if button.label == "Rebuild the index").click()
        page.run()
    assert estimate.call_args.args[1] == two_libraries["second"]
    assert estimate.call_args.args[2] == ["week 1/reading/b2.pdf"]
    next(button for button in page.button if button.label == "Cancel").click()
    page.run()

    with mock.patch("pdf_research_assistant.saved_answers.search", return_value={"answers": []}) as search:
        page.text_input(key="answer_search_text").set_value("enthusiasm")
        next(button for button in page.button if button.label == "Search").click()
        page.run()
    assert search.call_args.args[0] == two_libraries["root"] / "index" / "libraries" / "Course B"

    picker(page).set_value("course a")
    page.run()
    shown = texts(page)
    assert "Index available for 1 PDFs in the PDF folder." in shown
    assert "not in the index yet" not in shown
    assert two_libraries["bootstrap"].get_active_index_dir() == two_libraries["first_index"]

    # A reload keeps the library chosen.
    assert picker(open_page()).value == "course a"


def test_a_library_whose_folder_is_missing_says_so_and_switching_back_works(two_libraries, monkeypatch):
    from pdf_research_assistant import rebuild_client, rebuild_estimate

    monkeypatch.setattr(rebuild_estimate, "estimate_files", mock.Mock(return_value=fake_estimate()))
    start = mock.Mock()
    monkeypatch.setattr(rebuild_client, "start", start)
    # Library A has a PDF to add, so the page offers a rebuild for it.
    (two_libraries["root"] / "course a" / "a2.pdf").write_bytes(b"%PDF-1.4")
    page = open_page()
    add_library(page, "Course B", two_libraries["second"])
    second_index = two_libraries["bootstrap"].get_active_index_dir()
    write_index(second_index, {"b1.pdf": "b1"})
    before = (second_index / "files.zip").read_bytes()
    next(button for button in page.button if button.label == "Rebuild the index").click()
    page.run()
    assert "Start paid rebuild" in [button.label for button in page.button]

    # Unplugged at the confirm step.
    shutil.move(two_libraries["second"], two_libraries["root"] / "unplugged")
    next(button for button in page.button if button.label == "Start paid rebuild").click()
    page.run()
    assert not page.exception
    start.assert_not_called()
    errors = [item.value.replace("\\", "") for item in page.error]
    assert any(str(two_libraries["second"]).replace("\\", "") in error for error in errors)
    assert "Index available for 1 PDFs" in texts(page)
    labels = [button.label for button in page.button]
    assert "Rebuild the index" not in labels and "Start paid rebuild" not in labels
    assert (second_index / "files.zip").read_bytes() == before

    picker(page).set_value("course a")
    page.run()
    assert "can't be reached" not in texts(page)
    assert "Rebuild the index" in [button.label for button in page.button]

    picker(page).set_value("Course B")
    page.run()
    assert "can't be reached" in texts(page)

    # Plugged in again.
    shutil.move(two_libraries["root"] / "unplugged", two_libraries["second"])
    page.run()
    assert "can't be reached" not in texts(page)
    assert "Rebuild the index" in [button.label for button in page.button]


def test_a_question_after_switching_runs_with_the_new_librarys_settings(two_libraries, monkeypatch):
    from pdf_research_assistant import libraries

    libraries.add("Course B", str(two_libraries["second"]), "", two_libraries["bootstrap"].FIRST_LIBRARY,
                  two_libraries["root"] / "index")
    # The query process imports everything afresh, so it reads the library in use from libraries.json.
    for name in ("pdf_research_assistant.bootstrap", "pdf_research_assistant.query_once"):
        sys.modules.pop(name, None)
    query_once = importlib.import_module("pdf_research_assistant.query_once")
    recorded = {}

    async def fake_run_agent(_docs, _question, settings, **_kwargs):
        recorded["index"] = settings.agent.index
        raise RuntimeError("no paid call")

    monkeypatch.setattr(query_once, "run_agent", fake_run_agent)
    try:
        payload = query_once.run_query_payload("q")
    finally:
        sys.modules.pop("pdf_research_assistant.query_once", None)

    assert payload["ok"] is False
    assert recorded["index"].paper_directory == two_libraries["second"]
    assert recorded["index"].index_directory == two_libraries["root"] / "index" / "libraries" / "Course B"
    assert recorded["index"].manifest_file is None


def test_a_rebuild_result_stays_until_dismissed_and_only_shows_for_its_own_library(two_libraries, monkeypatch):
    from pdf_research_assistant import rebuild_client

    monkeypatch.setattr(rebuild_client, "_state", {"run": None, "result": None})
    process = mock.Mock()
    process.poll.return_value = 0
    with mock.patch("subprocess.Popen", return_value=process):
        run = rebuild_client.start(two_libraries["first_index"], 1)
    run["log_path"].write_text("Indexed after run: 1", encoding="utf-8")
    finished = "The index rebuild has finished."

    page = open_page()
    for _ in range(3):
        assert finished in texts(page)
        assert "Indexed after run: 1" in [block.value for block in page.code]
        page.run()
    # A second browser tab shows it too.
    other_tab = open_page()
    assert finished in texts(other_tab)

    add_library(page, "Course B", two_libraries["second"])
    assert finished not in texts(page)
    assert "Dismiss" not in [button.label for button in page.button]
    picker(page).set_value("course a")
    page.run()
    assert finished in texts(page)

    dismiss = next(button for button in page.button if button.label == "Dismiss")
    dismiss.click()
    page.run()
    assert not page.exception
    assert finished not in texts(page)
    # The other tab's button is gone by the time its click arrives, which must do no harm.
    next(button for button in other_tab.button if button.label == "Dismiss").click()
    other_tab.run()
    assert not other_tab.exception
    assert finished not in texts(other_tab)
