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
    # The stored text of each PDF, which the page looks for but does not read.
    (index_dir / "docs").mkdir(exist_ok=True)
    for filehash in entries.values():
        (index_dir / "docs" / f"{filehash}.zip").touch()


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


def test_the_page_offers_to_index_again_a_pdf_whose_stored_text_is_missing(two_libraries):
    (two_libraries["root"] / "course a" / "lost.pdf").write_bytes(b"%PDF-1.4")
    write_index(two_libraries["first_index"], {"a.pdf": "a1", "lost.pdf": "l1"})
    (two_libraries["first_index"] / "docs" / "l1.zip").unlink()

    page = open_page()

    shown = texts(page)
    assert "Index available for 1 PDFs in the PDF folder." in shown
    assert "1 PDF in the PDF folder is not in the index yet" in shown
    with mock.patch(
        "pdf_research_assistant.rebuild_estimate.estimate_files", return_value=fake_estimate()
    ) as estimate:
        next(button for button in page.button if button.label == "Rebuild the index").click()
        page.run()
    assert estimate.call_args.args[2] == ["lost.pdf"]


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


def move_library(two_libraries, monkeypatch, files: list[str]) -> Path:
    """Build library A's index of two PDFs the way a version from before #203 left it, then point the first library
    at a new folder holding these files."""
    from pdf_research_assistant import index_folders, index_record

    root, first_index = two_libraries["root"], two_libraries["first_index"]
    old = root / "course a"
    (old / "a2.pdf").write_bytes(b"%PDF-1.4")
    write_index(first_index, {"a.pdf": "a1", "a2.pdf": "a2"})
    index_record.remember(two_libraries["bootstrap"].build_settings(), first_index)
    (first_index.parent / index_folders.FOLDERS_FILE).unlink(missing_ok=True)
    shutil.rmtree(old)
    new = root / "another drive" / "course a"
    new.mkdir(parents=True)
    for name in files:
        (new / name).write_bytes(b"%PDF-1.4")
    monkeypatch.setenv("PAPER_DIR", str(new))
    sys.modules.pop("pdf_research_assistant.bootstrap", None)
    two_libraries["bootstrap"] = importlib.import_module("pdf_research_assistant.bootstrap")
    return new


def test_the_page_is_unchanged_after_the_pdf_folder_moves(two_libraries, monkeypatch):
    before = (two_libraries["first_index"] / "files.zip").parent.name
    new = move_library(two_libraries, monkeypatch, ["a.pdf", "a2.pdf"])

    page = open_page()

    shown = texts(page)
    assert "Index available for 2 PDFs in the PDF folder." in shown
    assert f"Active index: `{before}`" in shown
    assert str(new) in shown
    assert "not in the index yet" not in shown and "no longer match the index" not in shown
    assert not any(button.label == "Rebuild the index" for button in page.main.button)


def test_every_part_of_the_app_uses_the_same_index_after_a_move(two_libraries, monkeypatch):
    move_library(two_libraries, monkeypatch, ["a.pdf", "a2.pdf"])
    names = ("rebuild", "exhaustive", "query_once")
    for name in names:
        sys.modules.pop(f"pdf_research_assistant.{name}", None)
    rebuild, exhaustive, query_once = (importlib.import_module(f"pdf_research_assistant.{name}") for name in names)
    searched = {}

    async def fake_run_agent(_docs, _question, settings, **_kwargs):
        from paperqa.agents.search import get_directory_index

        # What a question does: PaperQA opens the index without building it.
        searched["index"] = (await get_directory_index(settings=settings, build=False)).index_name
        raise RuntimeError("no paid call")

    monkeypatch.setattr(query_once, "run_agent", fake_run_agent)
    try:
        assert query_once.run_query_payload("q")["error"] == "no paid call"
        assert rebuild.get_active_index_dir() == two_libraries["first_index"]
        assert (
            exhaustive.bootstrap.get_active_index_dir(exhaustive.build_exhaustive_settings())
            == two_libraries["first_index"]
        )
    finally:
        for name in names:
            sys.modules.pop(f"pdf_research_assistant.{name}", None)
    assert searched["index"] == two_libraries["first_index"].name


def test_a_folder_with_different_pdfs_leaves_the_old_index_alone(two_libraries, monkeypatch):
    move_library(two_libraries, monkeypatch, ["x.pdf"])
    before = (two_libraries["first_index"] / "files.zip").read_bytes()

    page = open_page()

    shown = texts(page)
    assert "Index not found" in shown
    assert "no longer match the index" in shown and "- PDF folder: was" in shown
    assert two_libraries["bootstrap"].get_active_index_dir() != two_libraries["first_index"]
    assert (two_libraries["first_index"] / "files.zip").read_bytes() == before


def test_a_moved_folder_missing_some_pdfs_keeps_the_index_and_says_so_before_a_rebuild(two_libraries, monkeypatch):
    first_index = two_libraries["first_index"]
    new = move_library(two_libraries, monkeypatch, ["a.pdf", "a2.pdf"])
    write_index(first_index, {"a.pdf": "a1", "a2.pdf": "a2", "a3.pdf": "a3"})
    assert sorted(path.name for path in new.iterdir()) == ["a.pdf", "a2.pdf"]

    page = open_page()

    assert two_libraries["bootstrap"].get_active_index_dir() == first_index
    assert "1 PDF in the index is no longer in scope" in texts(page)


def test_an_index_setting_changed_after_a_move_starts_a_new_index_and_back_finds_the_old_one(two_libraries, monkeypatch):
    from pdf_research_assistant import saved_settings

    move_library(two_libraries, monkeypatch, ["a.pdf", "a2.pdf"])
    saved_settings.save_value("chunk_chars", 3000)
    page = open_page()

    shown = texts(page)
    assert "Index not found" in shown and "- Chunk size (characters): was `5000`, now `3000`" in shown
    # The folder moved, but that is not why the index is not used.
    assert "- PDF folder: was" not in shown

    saved_settings.save_value("chunk_chars", 5000)
    page.run()
    assert "Index available for 2 PDFs in the PDF folder." in texts(page)


def sidebar_panels(page) -> dict:
    """Return each sidebar panel's title by its place in the sidebar, which is how the browser recognises a panel."""
    return {place: block.label for place, block in page.sidebar.children.items() if block.type == "expander"}


def click_local_llm_button(page, label):
    next(button for button in page.sidebar.button if button.label == label).click()
    page.run()
    assert not page.exception


def test_sidebar_panels_stay_in_place_when_the_answer_model_changes(two_libraries, monkeypatch):
    """A panel that moves is drawn again closed, which hides the message shown inside it."""
    from pdf_research_assistant import local_llm

    monkeypatch.setattr(local_llm, "CONFIG_PATH", two_libraries["root"] / "local_llm.json")
    monkeypatch.setattr(local_llm, "check_connection", mock.Mock(return_value=(True, "Ready: it works.")))
    page = open_page()
    before = sidebar_panels(page)
    assert "Local LLM setup" in before.values()
    next(box for box in page.sidebar.text_input if box.label == "Model name").set_value("llama3.2")

    click_local_llm_button(page, "Use this local model")

    assert "Ready: it works. Answers will now use this local model." in texts(page)
    assert "Answers come from a local model" in texts(page)
    assert sidebar_panels(page) == before

    click_local_llm_button(page, "Switch back to OpenAI")

    assert "Answers will now use OpenAI again." in texts(page)
    assert "Answers come from a local model" not in texts(page)
    assert sidebar_panels(page) == before


def test_sidebar_panels_stay_in_place_when_the_first_setting_is_saved_and_when_it_is_reset(two_libraries):
    """The button that goes back to the defaults is only there while a setting is saved, above most panels."""
    from pdf_research_assistant import saved_settings

    def reset_buttons():
        return [button for button in page.sidebar.button if button.label == "Go back to the default settings"]

    page = open_page()
    before = sidebar_panels(page)
    assert "Local LLM setup" in before.values()
    assert not reset_buttons()

    next(box for box in page.sidebar.selectbox if box.label == "Speed limits").set_value("Standard")
    page.run()

    assert not page.exception
    assert saved_settings.load() == {"rate_profile": "Standard"}
    assert len(reset_buttons()) == 1
    assert sidebar_panels(page) == before

    reset_buttons()[0].click()
    page.run()

    assert not page.exception
    assert saved_settings.load() == {}
    assert not reset_buttons()
    assert sidebar_panels(page) == before


def test_sidebar_panels_stay_in_place_when_switching_library_goes_off_and_on(two_libraries):
    """The note that switching is off is only there while a rebuild is going or waiting to start."""
    page = open_page()
    before = sidebar_panels(page)
    assert "Add library" in before.values()

    with mock.patch("pdf_research_assistant.rebuild_estimate.estimate_files", return_value=fake_estimate()):
        page.button(key="rebuild_offer_sidebar").click()
        page.run()

    assert not page.exception
    assert "Switching library is off" in texts(page)
    assert sidebar_panels(page) == before

    next(button for button in page.button if button.label == "Cancel").click()
    page.run()

    assert not page.exception
    assert "Switching library is off" not in texts(page)
    assert sidebar_panels(page) == before


def test_sidebar_panels_stay_in_place_when_a_library_is_added_and_remove_is_asked_about(two_libraries):
    """Remove library is only there with two libraries, and its confirm step takes more room than the button."""
    page = open_page()
    before = sidebar_panels(page)

    add_library(page, "Course B", two_libraries["second"])

    assert sidebar_panels(page) == before

    page.button(key="library_remove").click()
    page.run()

    assert not page.exception
    assert page.button(key="library_remove_confirm")
    assert sidebar_panels(page) == before

    page.button(key="library_remove_cancel").click()
    page.run()

    assert not page.exception
    assert page.button(key="library_remove")
    assert sidebar_panels(page) == before


def test_sidebar_panels_stay_in_place_when_a_library_cannot_be_added(two_libraries):
    page = open_page()
    before = sidebar_panels(page)

    add_library(page, "Course C", two_libraries["root"] / "no such folder")

    assert page.sidebar.error
    assert sidebar_panels(page) == before


def test_sidebar_panels_stay_in_place_when_a_before_answer_prompt_is_refused(two_libraries):
    page = open_page()
    before = sidebar_panels(page)

    for typed, refused in (("List the terms in {answer}", True), ("List the terms in {question}", False)):
        next(box for box in page.sidebar.text_area if box.label == "Before-answer prompt").set_value(typed)
        page.run()

        assert not page.exception
        assert ("This before-answer prompt was not saved" in texts(page)) is refused
        assert sidebar_panels(page) == before
