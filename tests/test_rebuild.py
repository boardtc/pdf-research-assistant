import asyncio
import contextlib
import importlib
import json
import os
import pickle
import subprocess
import sys
import time
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from helpers import write_files_zip

# How long the tests that write a real index still wait between tries, so Windows can let go of a file it holds
# for a moment after it is written (#170).
TEST_WRITE_PAUSE_SECONDS = 0.2


@pytest.fixture
def rebuild_index_module():
    from paperqa.agents.search import SearchIndex

    bootstrap_module = ModuleType("pdf_research_assistant.bootstrap")
    search_module = ModuleType("paperqa.agents.search")
    settings_object = mock.Mock()
    settings_object.agent.index.index_directory = Path("index-root")
    settings_object.agent.index.name = None
    settings_object.get_index_name.return_value = "active-index"
    settings_object.parsing.multimodal = False
    settings_object.embedding = "text-embedding-3-small"
    settings_object.llm = settings_object.summary_llm = settings_object.agent.agent_llm = "gpt-4o-mini"
    settings_object.embedding_config = settings_object.parsing.enrichment_llm_config = None
    settings_object.llm_config = settings_object.summary_llm_config = settings_object.agent.agent_llm_config = None

    bootstrap_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf", "paper_b.pdf"})
    bootstrap_module.FAILED_DOCUMENT_ADD_ID = "ERROR"
    bootstrap_module.build_settings = mock.Mock(return_value=settings_object)
    bootstrap_module.get_failed_files = mock.Mock(return_value=[])
    bootstrap_module.get_indexed_doc_count = mock.Mock(side_effect=[1, 2])
    bootstrap_module.get_files_to_index = mock.Mock(return_value=[])
    bootstrap_module.files_without_text = mock.Mock(return_value=set())
    bootstrap_module.get_files_in_scope = mock.Mock(return_value={"paper_a.pdf", "paper_b.pdf"})
    bootstrap_module.get_out_of_scope_files = mock.Mock(return_value=[])
    bootstrap_module.saved_scope = mock.Mock(return_value=("manifest", True))
    bootstrap_module.get_missing_listed_files = mock.Mock(return_value=[])
    bootstrap_module.get_index_entries = mock.Mock(return_value=set())
    bootstrap_module.normalize_file_location = mock.Mock(side_effect=str)
    bootstrap_module.load_allowed_manifest_paths = mock.Mock(return_value=set())
    bootstrap_module.PAPER_DIR = Path("papers")
    from pdf_research_assistant import libraries

    bootstrap_module.FIRST_LIBRARY = libraries.Library("papers", Path("papers"), None, Path("index-root"))
    bootstrap_module.LIBRARY = bootstrap_module.FIRST_LIBRARY
    bootstrap_module.use_library = mock.Mock(name="use_library")

    search_module.get_directory_index = mock.AsyncMock(name="get_directory_index")
    search_module.process_file = mock.AsyncMock(name="process_file")
    search_module.SearchIndex = SearchIndex

    with mock.patch.dict(
        sys.modules,
        {
            "pdf_research_assistant.bootstrap": bootstrap_module,
            "paperqa.agents.search": search_module,
        },
    ):
        sys.modules.pop("pdf_research_assistant.rebuild", None)
        module = importlib.import_module("pdf_research_assistant.rebuild")
        real_check = module.rebuild_client.describe_missing_folder
        # Never write a record of the index during tests. The made-up folder "papers" counts as there; any other
        # folder is really looked for.
        with mock.patch.object(module, "index_record"), mock.patch.object(
            module.rebuild_client,
            "describe_missing_folder",
            side_effect=lambda folder: None if folder == Path("papers") else real_check(folder),
        ), mock.patch.object(module, "pdf_is_gone", return_value=False):
            yield module
        sys.modules.pop("pdf_research_assistant.rebuild", None)


@pytest.mark.unit
def test_main_prints_manifest_summary_and_rebuild_counts_when_manifest_is_enabled(rebuild_index_module):
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf", "paper_b.pdf"})
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[1, 2])
    rebuild_index_module.get_failed_files = mock.Mock(return_value=[])

    # Mock print so the test can assert on the CLI status output.
    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    rebuild_index_module.get_directory_index.assert_awaited_once_with(
        settings=rebuild_index_module.settings,
        build=True,
    )
    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: 2"),
        mock.call("Indexed before run: 1"),
        mock.call("Indexed after run: 2"),
        mock.call("Failed PDFs: 0"),
    ]


@pytest.mark.unit
def test_main_counts_the_listed_pdfs_in_the_folder_and_names_the_others(rebuild_index_module):
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf", "gone_a.pdf", "gone_b.pdf"})
    rebuild_index_module.get_files_in_scope = mock.Mock(return_value={"paper_a.pdf"})
    rebuild_index_module.get_missing_listed_files = mock.Mock(return_value=["gone_a.pdf", "gone_b.pdf"])

    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    rebuild_index_module.get_files_in_scope.assert_called_once_with(Path("papers"))
    rebuild_index_module.get_missing_listed_files.assert_called_once_with({"paper_a.pdf"})
    assert print_mock.call_args_list[:4] == [
        mock.call("Manifest PDFs: 1"),
        mock.call("Manifest rows without a PDF in the folder: 2"),
        mock.call("NOT IN FOLDER: gone_a.pdf"),
        mock.call("NOT IN FOLDER: gone_b.pdf"),
    ]


@pytest.mark.unit
def test_main_prints_non_manifest_summary_when_no_paper_list_is_in_use(rebuild_index_module):
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value=set())
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[0, 3])
    rebuild_index_module.get_failed_files = mock.Mock(return_value=[])

    # Mock print so the test can assert on the non-manifest branch output.
    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: no paper list in use; indexing all PDFs under PAPER_DIR"),
        mock.call("Indexed before run: 0"),
        mock.call("Indexed after run: 3"),
        mock.call("Failed PDFs: 0"),
    ]


@pytest.mark.unit
def test_main_prints_each_failed_file_after_rebuild(rebuild_index_module):
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf"})
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[1, 1])
    rebuild_index_module.get_failed_files = mock.Mock(return_value=["bad_a.pdf", "bad_b.pdf"])

    # Mock print so the test can assert that each failed file is reported individually.
    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: 1"),
        mock.call("Indexed before run: 1"),
        mock.call("Indexed after run: 1"),
        mock.call("Failed PDFs: 2"),
        mock.call("FAILED: bad_a.pdf"),
        mock.call("FAILED: bad_b.pdf"),
    ]


@pytest.mark.unit
def test_main_retries_previously_failed_documents_from_the_active_index_before_rebuild(rebuild_index_module):
    active_index_dir = Path("index-root") / "active-index"
    rebuild_index_module.settings = mock.Mock()
    rebuild_index_module.settings.agent.index.index_directory = Path("index-root")
    rebuild_index_module.settings.agent.index.name = None
    rebuild_index_module.settings.get_index_name.return_value = "active-index"
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf"})
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[5, 6])
    rebuild_index_module.get_failed_files = mock.Mock(return_value=[])

    with mock.patch.object(
        rebuild_index_module,
        "clear_failed_documents_from_active_index",
        return_value=1,
    ) as clear_failed_mock:
        with mock.patch("builtins.print") as print_mock:
            asyncio.run(rebuild_index_module.async_main())

    clear_failed_mock.assert_called_once_with(active_index_dir)
    rebuild_index_module.get_indexed_doc_count.assert_has_calls(
        [mock.call(index_dir=active_index_dir), mock.call(index_dir=active_index_dir)]
    )
    rebuild_index_module.get_failed_files.assert_called_once_with(index_dir=active_index_dir)
    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: 1"),
        mock.call("Indexed before run: 5"),
        mock.call("Retrying 1 previously failed PDFs in the active index."),
        mock.call("Indexed after run: 6"),
        mock.call("Failed PDFs: 0"),
    ]


@pytest.mark.unit
def test_main_continues_when_directory_rebuild_raises_exception_group_and_reports_recorded_failed_files(
    rebuild_index_module,
):
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf"})
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[105, 105])
    rebuild_index_module.get_failed_files = mock.Mock(
        return_value=["Session 7/Sadler 2013 Opening-up-feedback-Teaching-learners-to-see Chapter.pdf"]
    )
    rebuild_index_module.get_directory_index = mock.AsyncMock(
        side_effect=ExceptionGroup("unhandled errors in a TaskGroup", [LookupError("unknown encoding: /SymbolSetEncoding")])
    )
    rebuild_index_module.get_files_to_index = mock.Mock(
        return_value=["Session 7/Sadler 2013 Opening-up-feedback-Teaching-learners-to-see Chapter.pdf"]
    )

    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: 1"),
        mock.call("Indexed before run: 105"),
        mock.call("Rebuild stopped with parser/indexing errors; recorded failed PDFs will be reported below."),
        mock.call("Indexed after run: 105"),
        mock.call("Failed PDFs: 1"),
        mock.call("FAILED: Session 7/Sadler 2013 Opening-up-feedback-Teaching-learners-to-see Chapter.pdf"),
        mock.call("The rebuild did not finish: 1 PDFs are not indexed yet. Run it again to carry on."),
    ]


@pytest.mark.unit
def test_main_prints_exception_messages_when_directory_rebuild_raises_exception_group_without_recorded_failed_files(
    rebuild_index_module,
):
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"paper_a.pdf"})
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[3, 3])
    rebuild_index_module.get_failed_files = mock.Mock(return_value=[])
    rebuild_index_module.get_directory_index = mock.AsyncMock(
        side_effect=ExceptionGroup(
            "unhandled errors in a TaskGroup",
            [
                LookupError("unknown encoding: /SymbolSetEncoding"),
                ValueError("bad metadata"),
            ],
        )
    )
    rebuild_index_module.get_files_to_index = mock.Mock(return_value=["paper_a.pdf"])

    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: 1"),
        mock.call("Indexed before run: 3"),
        mock.call("Rebuild stopped with parser/indexing errors before any failed PDFs were recorded."),
        mock.call("ERROR: unknown encoding: /SymbolSetEncoding"),
        mock.call("ERROR: bad metadata"),
        mock.call("Indexed after run: 3"),
        mock.call("Failed PDFs: 0"),
        mock.call("The rebuild did not finish: 1 PDFs are not indexed yet. Run it again to carry on."),
    ]


@pytest.mark.unit
def test_main_records_the_rebuilt_index_so_the_app_stops_warning_about_changed_settings(rebuild_index_module):
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[0, 2])

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    rebuild_index_module.index_record.remember.assert_called_once_with(
        rebuild_index_module.settings, Path("index-root") / "active-index"
    )


@pytest.mark.unit
def test_main_records_nothing_when_the_rebuild_left_the_index_empty(rebuild_index_module):
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[0, 0])

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    rebuild_index_module.index_record.remember.assert_not_called()


@pytest.mark.unit
def test_summarize_exception_messages_returns_single_message_for_non_group_exception(rebuild_index_module):
    assert rebuild_index_module.summarize_exception_messages(ValueError("bad metadata")) == ["bad metadata"]


@pytest.mark.unit
def test_main_runs_async_main_and_returns_zero(rebuild_index_module):
    with mock.patch.object(rebuild_index_module.asyncio, "run") as asyncio_run_mock:
        assert rebuild_index_module.main() == 0

    asyncio_run_mock.assert_called_once()
    asyncio_run_mock.call_args.args[0].close()


@pytest.mark.unit
def test_summarize_exception_messages_flattens_nested_exception_groups_in_order(rebuild_index_module):
    nested_group = ExceptionGroup(
        "outer",
        [
            LookupError("unknown encoding: /SymbolSetEncoding"),
            ExceptionGroup("inner", [ValueError("bad metadata")]),
        ],
    )

    assert rebuild_index_module.summarize_exception_messages(nested_group) == [
        "unknown encoding: /SymbolSetEncoding",
        "bad metadata",
    ]


@pytest.mark.unit
def test_get_active_index_dir_returns_current_settings_index_directory(rebuild_index_module):
    rebuild_index_module.settings = mock.Mock()
    rebuild_index_module.settings.agent.index.index_directory = Path("index-root")
    rebuild_index_module.settings.agent.index.name = None
    rebuild_index_module.settings.get_index_name.return_value = "active-index"

    assert rebuild_index_module.get_active_index_dir() == Path("index-root") / "active-index"


@pytest.mark.unit
def test_get_active_index_dir_uses_the_name_given_to_paperqa(rebuild_index_module):
    rebuild_index_module.settings.agent.index.name = "kept-index"

    assert rebuild_index_module.get_active_index_dir() == Path("index-root") / "kept-index"


@pytest.mark.unit
def test_describe_removed_is_empty_when_nothing_goes(rebuild_index_module):
    assert rebuild_index_module.describe_removed([]) is None


@pytest.mark.unit
def test_describe_removed_names_the_pdfs_up_to_a_limit(rebuild_index_module):
    describe = rebuild_index_module.describe_removed

    assert describe(["a.pdf"]).startswith("1 PDF in the index is no longer in the PDF folder or in scope")
    assert describe(["a.pdf"]).endswith(": a.pdf")
    assert describe([f"{n}.pdf" for n in range(5)]).endswith(": 0.pdf, 1.pdf, 2.pdf, 3.pdf, 4.pdf")
    assert describe([f"{n}.pdf" for n in range(7)]).startswith("7 PDFs in the index are no longer")
    assert describe([f"{n}.pdf" for n in range(7)]).endswith("4.pdf and 2 more")


@pytest.mark.unit
def test_print_estimate_says_first_which_pdfs_the_rebuild_will_remove(rebuild_index_module):
    module = rebuild_index_module
    module.get_out_of_scope_files = mock.Mock(return_value=["gone.pdf"])
    with mock.patch.object(module.rebuild_estimate, "estimate_files"), \
            mock.patch.object(module.rebuild_estimate, "describe", return_value=[]), \
            mock.patch("builtins.print") as print_mock:
        module.print_estimate({"paper_a.pdf", "paper_b.pdf"})

    assert print_mock.call_args_list[0] == mock.call(module.describe_removed(["gone.pdf"]))
    # The folder was read just before, so it is not read again.
    module.get_files_in_scope.assert_not_called()
    in_scope = {"paper_a.pdf", "paper_b.pdf"}
    module.get_out_of_scope_files.assert_called_once_with(module.get_active_index_dir(), files_in_scope=in_scope)


@pytest.mark.unit
def test_clear_failed_documents_from_active_index_returns_zero_when_files_zip_is_missing(
    rebuild_index_module, workspace_tmp_path
):
    assert rebuild_index_module.clear_failed_documents_from_active_index(workspace_tmp_path / "missing") == 0


@pytest.mark.unit
def test_clear_failed_documents_from_active_index_returns_zero_when_files_zip_is_unreadable(
    rebuild_index_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "files.zip").write_bytes(b"not-a-valid-archive")

    assert rebuild_index_module.clear_failed_documents_from_active_index(index_dir) == 0


@pytest.mark.unit
def test_clear_failed_documents_from_active_index_removes_only_failed_entries_and_rewrites_files_zip(
    rebuild_index_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    write_files_zip(
        index_dir,
        {
            "failed.pdf": rebuild_index_module.FAILED_DOCUMENT_ADD_ID,
            "kept.pdf": "abc123",
        },
    )

    removed_count = rebuild_index_module.clear_failed_documents_from_active_index(index_dir)
    rewritten_payload = pickle.loads(zlib.decompress((index_dir / "files.zip").read_bytes()))

    assert removed_count == 1
    assert rewritten_payload == {"kept.pdf": "abc123"}


# Stopping between PDFs


def _stop_file(workspace_tmp_path, monkeypatch, exists):
    stop = workspace_tmp_path / "rebuild.stop"
    if exists:
        stop.write_text("stop", encoding="utf-8")
    monkeypatch.setenv("PDF_RESEARCH_STOP_FILE", str(stop))
    return stop


@pytest.mark.unit
def test_stop_requested_is_false_when_the_app_gave_no_stop_file(rebuild_index_module, monkeypatch):
    monkeypatch.delenv("PDF_RESEARCH_STOP_FILE", raising=False)

    assert rebuild_index_module.stop_requested() is False


@pytest.mark.unit
def test_stop_requested_is_false_until_the_stop_file_appears(rebuild_index_module, workspace_tmp_path, monkeypatch):
    stop = _stop_file(workspace_tmp_path, monkeypatch, exists=False)

    assert rebuild_index_module.stop_requested() is False
    stop.write_text("stop", encoding="utf-8")
    assert rebuild_index_module.stop_requested() is True


@pytest.mark.unit
def test_the_stop_check_names_the_same_variable_and_exit_code_as_the_app_side(rebuild_index_module):
    from pdf_research_assistant import rebuild_client

    assert rebuild_index_module.rebuild_client.STOP_ENV == rebuild_client.STOP_ENV == "PDF_RESEARCH_STOP_FILE"
    assert rebuild_index_module.rebuild_client.STOPPED_EXIT_CODE == 3


def _process_file_reading(module, ran):
    """Return a stand-in for PaperQA's process_file, for PDFs the index does not hold: it takes a turn, then reads the
    PDF through the rebuild's wrapper of Docs.aadd."""

    async def read(docs, path):
        ran.append(path)

    aadd = module.mark_started(read)

    async def original(path, semaphore):
        async with semaphore:
            await aadd("docs", path)
            return "indexed"

    return original


@pytest.mark.unit
def test_a_pdf_is_indexed_as_usual_when_no_stop_was_asked_for(rebuild_index_module, workspace_tmp_path, monkeypatch):
    import anyio

    _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    ran = []
    wrapped = rebuild_index_module.stop_between_pdfs(_process_file_reading(rebuild_index_module, ran))

    assert asyncio.run(wrapped("a.pdf", anyio.Semaphore(1))) == "indexed"
    assert ran == ["a.pdf"]
    assert rebuild_index_module.stop_state["skipped"] == 0


@pytest.mark.unit
def test_a_pdf_that_has_not_started_is_skipped_once_a_stop_was_asked_for(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    import anyio

    _stop_file(workspace_tmp_path, monkeypatch, exists=True)
    ran = []
    semaphore = anyio.Semaphore(1)
    wrapped = rebuild_index_module.stop_between_pdfs(_process_file_reading(rebuild_index_module, ran))

    async def run_twice():
        # The second call would wait for ever if the first kept its place in the semaphore.
        return [await wrapped("a.pdf", semaphore), await wrapped("b.pdf", semaphore)]

    assert asyncio.run(asyncio.wait_for(run_twice(), 5)) == [None, None]
    assert ran == []
    assert rebuild_index_module.stop_state["skipped"] == 2


@pytest.mark.unit
def test_a_pdf_the_index_already_holds_is_not_turned_away_by_a_stop(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    import anyio

    _stop_file(workspace_tmp_path, monkeypatch, exists=True)

    async def original(path, semaphore):
        # PaperQA does not read a PDF its index holds.
        async with semaphore:
            return "already indexed"

    wrapped = rebuild_index_module.stop_between_pdfs(original)

    assert asyncio.run(wrapped("a.pdf", anyio.Semaphore(1))) == "already indexed"
    assert rebuild_index_module.stop_state["skipped"] == 0


@pytest.mark.unit
def test_a_pdf_is_not_counted_as_turned_away_by_a_stop_once_the_folder_has_gone(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    import anyio

    _stop_file(workspace_tmp_path, monkeypatch, exists=True)
    monkeypatch.setitem(rebuild_index_module.run_state, "folder_gone", "The PDF folder is missing.")
    ran = []
    semaphore = anyio.Semaphore(1)
    wrapped = rebuild_index_module.stop_between_pdfs(_process_file_reading(rebuild_index_module, ran))

    async def run_twice():
        # The second call would wait for ever if the first kept its place in the semaphore.
        return [await wrapped("a.pdf", semaphore), await wrapped("b.pdf", semaphore)]

    assert asyncio.run(asyncio.wait_for(run_twice(), 5)) == [None, None]
    assert ran == []
    assert rebuild_index_module.stop_state["skipped"] == 0


@pytest.mark.unit
def test_paperqa_does_not_record_a_pdf_turned_away_by_a_stop_as_failed(rebuild_index_module):
    # process_file records a PDF as failed for any Exception raised while it is read.
    assert not issubclass(rebuild_index_module._StopRequested, Exception)


@pytest.mark.unit
def test_a_pdf_already_being_indexed_is_finished_when_a_stop_is_asked_for(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    import anyio

    stop = _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    finished = []

    async def original(path, semaphore):
        async with semaphore:
            stop.write_text("stop", encoding="utf-8")
            finished.append(path)
            return "indexed"

    wrapped = rebuild_index_module.stop_between_pdfs(original)

    assert asyncio.run(wrapped("a.pdf", anyio.Semaphore(1))) == "indexed"
    assert finished == ["a.pdf"]
    assert rebuild_index_module.stop_state["skipped"] == 0


@pytest.mark.unit
def test_the_wrapper_finds_the_semaphore_by_name_even_when_it_is_passed_as_a_keyword(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    import anyio

    _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    monkeypatch.setitem(rebuild_index_module.run_state, "folder_gone", "The PDF folder is missing.")
    ran = []
    wrapped = rebuild_index_module.stop_between_pdfs(_process_file_reading(rebuild_index_module, ran))

    assert asyncio.run(wrapped("a.pdf", semaphore=anyio.Semaphore(1))) is None
    assert ran == []


@pytest.mark.unit
def test_paperqas_process_file_still_takes_the_semaphore_the_stop_check_relies_on():
    import inspect

    from paperqa.agents import search

    assert "semaphore" in inspect.signature(search.process_file).parameters
    assert "process_file" in inspect.getsource(search.get_directory_index)


@pytest.mark.unit
def test_main_swaps_in_the_stop_check_only_while_the_directory_index_is_built(rebuild_index_module):
    search_module = sys.modules["paperqa.agents.search"]
    original = search_module.process_file
    seen = []

    async def build(settings, build):
        seen.append(search_module.process_file)

    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=build)

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    assert seen[0] is not original
    assert search_module.process_file is original


@pytest.mark.unit
def test_main_puts_the_original_process_file_back_when_the_build_fails(rebuild_index_module):
    search_module = sys.modules["paperqa.agents.search"]
    original = search_module.process_file
    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=ExceptionGroup("x", [ValueError("bad")]))

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    assert search_module.process_file is original


@pytest.mark.unit
def test_main_says_how_many_pdfs_were_not_started_after_a_stop(rebuild_index_module):
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[1, 2])

    async def build(settings, build):
        rebuild_index_module.stop_state["skipped"] = 4

    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=build)

    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    assert mock.call(
        "Stopped at your request: 4 PDFs were not started. PDFs already started were finished and saved."
    ) in print_mock.call_args_list


@pytest.mark.unit
def test_main_exits_with_the_stopped_code_when_pdfs_were_skipped(rebuild_index_module):
    async def stopped_run(files_in_scope, files):
        rebuild_index_module.stop_state["skipped"] = 2

    with mock.patch.object(rebuild_index_module, "async_main", side_effect=stopped_run):
        assert rebuild_index_module.main() == 3


# A rebuild must not wait for hours on the index folder's writer lock (#134).


@pytest.mark.unit
def test_main_swaps_in_the_lock_capped_index_only_while_the_directory_index_is_built(rebuild_index_module):
    search_module = sys.modules["paperqa.agents.search"]
    original = search_module.SearchIndex
    seen = []

    async def build(settings, build):
        seen.append(search_module.SearchIndex)

    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=build)

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    assert seen[0] is not original
    assert issubclass(seen[0], original)
    assert search_module.SearchIndex is original


@pytest.mark.unit
def test_main_puts_the_original_index_class_back_when_the_build_fails(rebuild_index_module):
    search_module = sys.modules["paperqa.agents.search"]
    original = search_module.SearchIndex
    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=ExceptionGroup("x", [ValueError("bad")]))

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    assert search_module.SearchIndex is original


def _build_that_leaves_a_writer(rebuild_index_module, writers, error=None):
    """Return a stand-in for PaperQA's build that opens an index, gives it a writer, and maybe fails."""
    search_module = sys.modules["paperqa.agents.search"]

    async def build(settings, build):
        index = search_module.SearchIndex(index_directory="unused")
        index._writer = mock.Mock(name="writer")
        writers.append((index, index._writer))
        if error:
            raise error

    return build


@pytest.mark.integration
def test_main_lets_go_of_the_writer_a_failed_build_left_holding_the_lock(rebuild_index_module):
    writers = []
    rebuild_index_module.get_directory_index = mock.AsyncMock(
        side_effect=_build_that_leaves_a_writer(
            rebuild_index_module, writers, ExceptionGroup("x", [PermissionError(13, "Access is denied")])
        )
    )

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    index, writer = writers[0]
    writer.wait_merging_threads.assert_called_once_with()
    assert index._writer is None


@pytest.mark.integration
def test_main_lets_go_of_any_writer_left_after_a_build_that_finished(rebuild_index_module):
    writers = []
    rebuild_index_module.get_directory_index = mock.AsyncMock(
        side_effect=_build_that_leaves_a_writer(rebuild_index_module, writers)
    )

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    index, writer = writers[0]
    writer.wait_merging_threads.assert_called_once_with()
    assert index._writer is None


@pytest.mark.integration
def test_main_forgets_the_indexes_of_earlier_rebuilds(rebuild_index_module):
    rebuild_index_module.get_indexed_doc_count = mock.Mock(return_value=1)
    writers = []
    rebuild_index_module.get_directory_index = mock.AsyncMock(
        side_effect=_build_that_leaves_a_writer(rebuild_index_module, writers)
    )

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())
        first_index, _writer = writers[0]
        first_index._writer = later_writer = mock.Mock(name="later writer")
        asyncio.run(rebuild_index_module.async_main())

    later_writer.wait_merging_threads.assert_not_called()


@pytest.fixture
def locked_index_folder(workspace_tmp_path):
    """Yield a folder whose index writer lock another index holds, as a failed write leaves it."""
    from paperqa.agents.search import SearchIndex

    holder = SearchIndex(index_name="locked", index_directory=workspace_tmp_path)

    async def take_lock():
        async with holder.writer():
            pass

    asyncio.run(take_lock())
    yield workspace_tmp_path
    holder._writer.wait_merging_threads()


@pytest.fixture
def counted_lock_waits(monkeypatch):
    """Count the pauses between tries for the lock, and skip them."""
    real_sleep = asyncio.sleep
    pauses = []

    async def no_pause(seconds, *args, **kwargs):
        pauses.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_pause)
    return pauses


def _capped_index(rebuild_index_module, folder):
    from paperqa.agents.search import SearchIndex

    return rebuild_index_module.lock_capped_index(SearchIndex)(index_name="locked", index_directory=folder)


@pytest.mark.integration
def test_adding_a_pdf_gives_up_on_a_held_lock_after_the_capped_tries(
    rebuild_index_module, locked_index_folder, counted_lock_waits
):
    from tenacity import RetryError

    index = _capped_index(rebuild_index_module, locked_index_folder)
    document = {"file_location": "a.pdf", "body": "text", "title": "A", "year": "2026"}

    with pytest.raises(RetryError):
        asyncio.run(index.add_document(document))

    assert len(counted_lock_waits) == rebuild_index_module.LOCK_ATTEMPTS - 1


@pytest.mark.integration
def test_adding_a_pdf_never_tries_for_the_lock_more_than_the_cap(
    rebuild_index_module, locked_index_folder, counted_lock_waits
):
    from tenacity import RetryError

    index = _capped_index(rebuild_index_module, locked_index_folder)
    document = {"file_location": "a.pdf", "body": "text", "title": "A", "year": "2026"}

    with pytest.raises(RetryError):
        asyncio.run(index.add_document(document, lock_acquisition_max_retries=1000))

    assert len(counted_lock_waits) == rebuild_index_module.LOCK_ATTEMPTS - 1


@pytest.mark.integration
def test_saving_the_index_gives_up_on_a_held_lock_after_the_capped_tries(
    rebuild_index_module, locked_index_folder, counted_lock_waits
):
    index = _capped_index(rebuild_index_module, locked_index_folder)

    with pytest.raises(Exception, match="Failed to acquire lock"):
        asyncio.run(index.save_index())

    assert len(counted_lock_waits) == rebuild_index_module.LOCK_ATTEMPTS - 1


@pytest.mark.integration
def test_removing_a_pdf_gives_up_on_a_held_lock_after_the_capped_tries(
    rebuild_index_module, locked_index_folder, counted_lock_waits
):
    write_files_zip(locked_index_folder / "locked", {"a.pdf": "hash", "b.pdf": "other"})
    index = _capped_index(rebuild_index_module, locked_index_folder)

    with pytest.raises(Exception, match="Failed to acquire lock"):
        asyncio.run(index.remove_from_index("a.pdf"))

    assert len(counted_lock_waits) == rebuild_index_module.LOCK_ATTEMPTS - 1


@pytest.mark.unit
def test_the_lock_cap_is_the_one_saved_answers_uses(rebuild_index_module):
    from pdf_research_assistant import saved_answers

    assert rebuild_index_module.LOCK_ATTEMPTS == saved_answers.LOCK_ATTEMPTS
    assert rebuild_index_module.release_writer is saved_answers.release_writer


# On Windows, tantivy now and then fails to create a new file of the index with "Access is denied" (#157).

WRITE_ERROR = (
    "Failed to open file for write: 'IoError { io_error: Os { code: 5, kind: PermissionDenied, message: "
    '"Access is denied." }, filepath: "89fae2c035d04722bf5746835c1243dd.fast" }\''
)


@pytest.mark.parametrize(
    "message",
    [
        WRITE_ERROR,
        "An index writer was killed.",
        "The index writer was killed. It can happen if an indexing worker encountered an Io error for instance.",
        "A worker thread encountered an error (io::Error most likely) or panicked.",
        "An IO error occurred: 'Access is denied. (os error 5)'",
        "Failed to open file for write: 'FileAlreadyExists(\"7f0674f636a6469cbc31c159e736edc6.13.del\")'",
    ],
)
@pytest.mark.unit
def test_a_failed_write_of_an_index_file_counts_as_a_write_error(rebuild_index_module, message):
    assert rebuild_index_module.is_write_error(ValueError(message)) is True


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Failed to acquire Lockfile: LockBusy."),
        ValueError("bad metadata"),
        PermissionError(13, "Access is denied"),
    ],
)
@pytest.mark.unit
def test_other_errors_do_not_count_as_write_errors(rebuild_index_module, error):
    assert rebuild_index_module.is_write_error(error) is False


class _FailingWriter:
    """Stands in for a tantivy writer: fails the named step `times` times, otherwise passes it to the real one."""

    def __init__(self, real, step, times=1, message=WRITE_ERROR, after=False):
        self.real, self.step, self.left, self.message, self.after = real, step, times, message, after

    def __getattr__(self, name):
        attribute = getattr(self.real, name)
        if name != self.step:
            return attribute

        def call(*args, **kwargs):
            if self.left:
                self.left -= 1
                if self.after:
                    # The step's work is done, and only then does it fail.
                    attribute(*args, **kwargs)
                raise ValueError(self.message)
            return attribute(*args, **kwargs)

        return call


@pytest.fixture
def no_write_pauses(monkeypatch):
    """Count the pauses before each new try at a write, and cut them short.

    Each still lasts a moment, because Windows may hold an index file that was just written, and the tests that
    write a real index then fail every try at once (#170).
    """
    real_sleep = asyncio.sleep
    pauses = []

    async def no_pause(seconds, *args, **kwargs):
        pauses.append(seconds)
        await real_sleep(min(seconds, TEST_WRITE_PAUSE_SECONDS))

    monkeypatch.setattr(asyncio, "sleep", no_pause)
    return pauses


@pytest.mark.unit
def test_no_write_pauses_still_waits_a_moment_so_windows_can_let_go_of_a_file(no_write_pauses):
    # A real index file that Windows holds for a moment after it is written must not fail every try at once (#170).
    start = time.perf_counter()

    asyncio.run(asyncio.sleep(30))

    assert no_write_pauses == [30]
    assert TEST_WRITE_PAUSE_SECONDS * 0.9 <= time.perf_counter() - start < 5


def _doc(name, body=None):
    return {"file_location": name, "body": body or f"text of {name}", "title": name, "year": "2026"}


def _real_capped_index(rebuild_index_module, folder):
    from paperqa.agents.search import SearchIndex

    capped = rebuild_index_module.lock_capped_index(SearchIndex)
    capped.opened.clear()
    return capped(index_name="written", index_directory=folder, fields=["file_location", "body", "title", "year"])


def _indexed_names(index) -> list[str]:
    async def read():
        tantivy_index = await index.index
        tantivy_index.reload()
        searcher = tantivy_index.searcher()
        return sorted(
            searcher.doc(address)["file_location"][0]
            for _score, address in searcher.search(tantivy_index.parse_query("*"), 100).hits
        )

    return asyncio.run(read())


def _close(index):
    """Let go of the index's writer, so the test folder can be deleted."""
    from pdf_research_assistant.saved_answers import release_writer

    # A writer whose thread really failed raises here too, so this goes through the forgiving release.
    release_writer(index)


@pytest.mark.integration
def test_a_save_that_fails_to_write_is_tried_again_with_every_unsaved_pdf(
    rebuild_index_module, workspace_tmp_path, no_write_pauses
):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        await index.add_document(_doc("b.pdf"))
        index._writer = _FailingWriter(index._writer, "commit")
        with mock.patch("builtins.print") as print_mock:
            await index.save_index()
        return print_mock

    print_mock = asyncio.run(run())

    assert _indexed_names(index) == ["a.pdf", "b.pdf"]
    assert set(asyncio.run(index.index_files)) == {"a.pdf", "b.pdf"}
    assert index.unsaved == []
    # On Windows a real "Access is denied" can add a try of its own.
    assert no_write_pauses[0] == rebuild_index_module.WRITE_RETRY_PAUSE_SECONDS
    assert print_mock.call_args_list[0] == mock.call(
        f"Writing the index failed; trying again (try 2 of {rebuild_index_module.WRITE_ATTEMPTS}): {WRITE_ERROR}"
    )
    _close(index)


@pytest.mark.integration
def test_a_save_whose_commit_landed_before_it_failed_does_not_add_the_pdfs_twice(
    rebuild_index_module, workspace_tmp_path, no_write_pauses
):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        await index.add_document(_doc("b.pdf"))
        index._writer = _FailingWriter(index._writer, "commit", after=True)
        with mock.patch("builtins.print"):
            await index.save_index()

    asyncio.run(run())

    assert _indexed_names(index) == ["a.pdf", "b.pdf"]
    assert set(asyncio.run(index.index_files)) == {"a.pdf", "b.pdf"}
    assert index.unsaved == []
    _close(index)


@pytest.mark.parametrize(
    ("before", "after", "landed"),
    [
        ('{"opstamp": 1}', '{"opstamp": 1}', False),
        ('{"opstamp": 1}', '{"opstamp": 3}', True),
        # When either could not be read, the PDFs are added again: twice in the index is better than not at all.
        (None, '{"opstamp": 3}', False),
        ('{"opstamp": 1}', None, False),
    ],
)
@pytest.mark.unit
def test_a_commit_landed_only_when_the_index_record_changed(rebuild_index_module, before, after, landed):
    assert rebuild_index_module.commit_landed(before, after) is landed


@pytest.mark.integration
def test_reading_the_index_record_gives_its_text(rebuild_index_module, workspace_tmp_path):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        await index.save_index()
        return await index.read_meta()

    meta = asyncio.run(run())

    assert meta == (workspace_tmp_path / "written" / "index" / "meta.json").read_text(encoding="utf-8")
    _close(index)


@pytest.mark.integration
def test_reading_the_index_record_gives_none_before_there_is_one(rebuild_index_module, workspace_tmp_path):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    assert asyncio.run(index.read_meta()) is None


@pytest.mark.integration
def test_reading_the_index_record_gives_none_when_it_cannot_be_read(rebuild_index_module, workspace_tmp_path):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        await index.save_index()
        with mock.patch.object(Path, "read_text", side_effect=PermissionError(13, "Access is denied")):
            return await index.read_meta()

    assert asyncio.run(run()) is None
    _close(index)


@pytest.mark.integration
def test_a_save_that_keeps_failing_to_write_gives_up_after_the_capped_tries(
    rebuild_index_module, workspace_tmp_path, no_write_pauses
):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)
    real_writer = type(index).writer

    @contextlib.asynccontextmanager
    async def failing_writer(self, reset=False):
        async with real_writer(self, reset=False) as writer:
            if not isinstance(writer, _FailingWriter):
                self._writer = _FailingWriter(writer, "commit", times=99)
            yield self._writer
        if reset:
            self._writer = None

    async def run():
        await index.add_document(_doc("a.pdf"))
        with mock.patch.object(type(index), "writer", failing_writer), mock.patch("builtins.print"):
            await index.save_index()

    with pytest.raises(ValueError) as raised:
        asyncio.run(run())

    # On Windows the last try can also fail for real, in tantivy's own words.
    assert rebuild_index_module.is_write_error(raised.value)
    assert len(no_write_pauses) == rebuild_index_module.WRITE_ATTEMPTS - 1
    assert no_write_pauses == sorted(no_write_pauses)
    assert index.unsaved == [("add", _doc("a.pdf"))]
    _close(index)


@pytest.mark.integration
def test_a_save_that_fails_for_another_reason_is_not_tried_again(rebuild_index_module, workspace_tmp_path, no_write_pauses):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        index._writer = _FailingWriter(index._writer, "commit", message="bad metadata")
        await index.save_index()

    with pytest.raises(ValueError, match="bad metadata"):
        asyncio.run(run())

    assert no_write_pauses == []
    _close(index)


@pytest.mark.integration
def test_adding_a_pdf_after_the_writer_was_killed_starts_a_new_writer_with_the_unsaved_pdfs(
    rebuild_index_module, workspace_tmp_path, no_write_pauses
):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        index._writer = _FailingWriter(index._writer, "add_document", message="An index writer was killed.")
        with mock.patch("builtins.print"):
            await index.add_document(_doc("b.pdf"))
        await index.save_index()

    asyncio.run(run())

    assert _indexed_names(index) == ["a.pdf", "b.pdf"]
    assert no_write_pauses[0] == rebuild_index_module.WRITE_RETRY_PAUSE_SECONDS
    _close(index)


@pytest.mark.integration
def test_a_pdf_already_in_the_index_is_not_added_or_remembered_again(rebuild_index_module, workspace_tmp_path):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        await index.add_document(_doc("a.pdf"))

    asyncio.run(run())

    assert index.unsaved == [("add", _doc("a.pdf"))]
    _close(index)


@pytest.mark.integration
def test_a_removal_is_saved_when_its_first_write_fails(rebuild_index_module, workspace_tmp_path, no_write_pauses):
    index = _real_capped_index(rebuild_index_module, workspace_tmp_path)

    async def run():
        await index.add_document(_doc("a.pdf"))
        await index.save_index()
        await index.add_document(_doc("b.pdf"))
        index._writer = _FailingWriter(index._writer, "commit")
        with mock.patch("builtins.print"):
            await index.remove_from_index("a.pdf")

    asyncio.run(run())

    saved = pickle.loads(zlib.decompress((workspace_tmp_path / "written" / "files.zip").read_bytes()))
    assert list(saved) == ["b.pdf"]
    assert "b.pdf" in _indexed_names(index)
    assert index.unsaved == []
    _close(index)


@pytest.mark.integration
def test_a_new_index_starts_with_nothing_unsaved(rebuild_index_module, workspace_tmp_path):
    first = _real_capped_index(rebuild_index_module, workspace_tmp_path)
    asyncio.run(first.add_document(_doc("a.pdf")))
    _close(first)

    second = _real_capped_index(rebuild_index_module, workspace_tmp_path / "other")

    assert second.unsaved == []


# A rebuild that did not finish says so and how many PDFs are left, and exits with an error (#157).


@pytest.mark.unit
def test_main_says_how_many_pdfs_are_left_when_the_build_fails(rebuild_index_module):
    active_index_dir = Path("index-root") / "active-index"
    rebuild_index_module.get_allowed_paths = mock.Mock(return_value={"a.pdf", "b.pdf", "c.pdf"})
    rebuild_index_module.get_indexed_doc_count = mock.Mock(side_effect=[0, 1])
    rebuild_index_module.get_files_to_index = mock.Mock(return_value=["b.pdf", "c.pdf"])
    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=ExceptionGroup("x", [ValueError(WRITE_ERROR)]))

    with mock.patch("builtins.print") as print_mock:
        asyncio.run(rebuild_index_module.async_main())

    rebuild_index_module.get_files_to_index.assert_called_once_with(active_index_dir)
    assert print_mock.call_args_list == [
        mock.call("Manifest PDFs: 3"),
        mock.call("Indexed before run: 0"),
        mock.call("Rebuild stopped with parser/indexing errors before any failed PDFs were recorded."),
        mock.call(f"ERROR: {WRITE_ERROR}"),
        mock.call("Indexed after run: 1"),
        mock.call("Failed PDFs: 0"),
        mock.call("The rebuild did not finish: 2 PDFs are not indexed yet. Run it again to carry on."),
    ]
    assert rebuild_index_module.run_state["failed"] is True


@pytest.mark.unit
def test_main_does_not_count_the_pdfs_left_after_a_build_that_finished(rebuild_index_module):
    rebuild_index_module.run_state["failed"] = True

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    rebuild_index_module.get_files_to_index.assert_not_called()
    assert rebuild_index_module.run_state["failed"] is False


@pytest.mark.unit
def test_main_exits_with_the_failed_code_when_the_build_did_not_finish(rebuild_index_module):
    async def failed_run(files_in_scope, files):
        rebuild_index_module.run_state["failed"] = True

    with mock.patch.object(rebuild_index_module, "async_main", side_effect=failed_run):
        assert rebuild_index_module.main() == 4


@pytest.mark.unit
def test_main_exits_with_the_failed_code_even_when_a_stop_was_asked_for_too(rebuild_index_module):
    async def failed_and_stopped_run(files_in_scope, files):
        rebuild_index_module.run_state["failed"] = True
        rebuild_index_module.stop_state["skipped"] = 2

    with mock.patch.object(rebuild_index_module, "async_main", side_effect=failed_and_stopped_run):
        assert rebuild_index_module.main() == 4


@pytest.mark.unit
def test_the_failed_exit_code_is_the_one_the_app_side_reads(rebuild_index_module):
    from pdf_research_assistant import rebuild_client

    assert rebuild_index_module.rebuild_client.FAILED_EXIT_CODE == rebuild_client.FAILED_EXIT_CODE == 4


# The rough cost before a rebuild and the real cost after it (#153).


def _embedding_response():
    import litellm

    return litellm.EmbeddingResponse()


def _completion_response():
    import litellm

    return litellm.ModelResponse()


@pytest.mark.unit
def test_cost_kind_tells_embeddings_from_citation_reading_and_enrichment(rebuild_index_module):
    module = rebuild_index_module

    assert module.cost_kind(_embedding_response()) == "embeddings"
    assert module.cost_kind(_completion_response()) == "citations"
    token = module.enriching.set(True)
    try:
        assert module.cost_kind(_completion_response()) == "enrichment"
    finally:
        module.enriching.reset(token)


@pytest.mark.unit
def test_cost_counter_adds_each_calls_cost_to_its_kind(rebuild_index_module):
    module = rebuild_index_module
    tracker = mock.Mock(lifetime_cost_usd=1.0)
    counter = module.CostCounter(tracker)

    async def calls():
        # The tracker adds a call's cost to its running total before it calls back.
        tracker.lifetime_cost_usd = 1.25
        await counter(_embedding_response())
        tracker.lifetime_cost_usd = 1.75
        await counter(_completion_response())
        tracker.lifetime_cost_usd = 1.80
        await counter(_embedding_response())

    asyncio.run(calls())

    assert counter.costs == pytest.approx({"embeddings": 0.30, "enrichment": 0.0, "citations": 0.50})


@pytest.mark.unit
def test_mark_enrichment_marks_the_calls_made_while_describing_pictures(rebuild_index_module):
    module = rebuild_index_module
    seen = []

    async def describe_pictures(parsed_text):
        async def one_picture():
            seen.append(module.enriching.get())

        # PaperQA describes the pictures side by side, in tasks of their own.
        await asyncio.gather(one_picture(), one_picture())
        return f"described {parsed_text}"

    make = module.mark_enrichment(lambda settings: describe_pictures)

    async def run():
        result = await make("settings")("text")
        seen.append(module.enriching.get())
        return result

    assert asyncio.run(run()) == "described text"
    assert seen == [True, True, False]


@pytest.mark.unit
def test_rebuild_counting_costs_reports_what_each_kind_of_call_cost(rebuild_index_module, workspace_tmp_path, monkeypatch):
    from lmi.cost_tracker import GLOBAL_COST_TRACKER
    from paperqa.settings import Settings

    module = rebuild_index_module
    cost_file = workspace_tmp_path / "rebuild.cost.json"
    monkeypatch.setenv(module.rebuild_client.COST_ENV, str(cost_file))
    original_enricher = Settings.make_media_enricher
    callbacks_before = list(GLOBAL_COST_TRACKER._callbacks)

    async def rebuild(files_in_scope, files):
        assert GLOBAL_COST_TRACKER.enabled.get() is True
        assert Settings.make_media_enricher is not original_enricher
        GLOBAL_COST_TRACKER.lifetime_cost_usd += 0.002
        await GLOBAL_COST_TRACKER._callbacks[-1](_embedding_response())

    with mock.patch.object(module, "async_main", side_effect=rebuild):
        with mock.patch("builtins.print") as print_mock:
            asyncio.run(module.rebuild_counting_costs())

    costs = {"embeddings": pytest.approx(0.002), "enrichment": 0.0, "citations": 0.0}
    record = json.loads(cost_file.read_text(encoding="utf-8"))
    assert {kind: record[kind] for kind in module.rebuild_client.COST_KINDS} == costs
    assert record["usage"]["embeddings"]["calls"] == 1
    print_mock.assert_any_call(module.rebuild_client.describe_cost(module.rebuild_client.read_cost(cost_file)))
    assert Settings.make_media_enricher is original_enricher
    assert GLOBAL_COST_TRACKER._callbacks == callbacks_before


@pytest.mark.unit
def test_rebuild_counting_costs_still_reports_the_cost_when_the_rebuild_fails(rebuild_index_module, monkeypatch):
    module = rebuild_index_module
    monkeypatch.delenv(module.rebuild_client.COST_ENV, raising=False)

    with mock.patch.object(module, "async_main", side_effect=RuntimeError("crash")):
        with mock.patch("builtins.print") as print_mock:
            with pytest.raises(RuntimeError):
                asyncio.run(module.rebuild_counting_costs())

    assert print_mock.call_args_list[0] == mock.call(
        module.rebuild_client.describe_cost(module.rebuild_client.empty_costs())
    )


@pytest.mark.unit
def test_print_estimate_prints_the_rough_cost_of_the_pdfs_still_to_index(rebuild_index_module):
    module = rebuild_index_module
    module.get_files_to_index = mock.Mock(return_value=["new.pdf"])
    result = mock.Mock(identical=None)

    with mock.patch.object(module.rebuild_estimate, "estimate_files", return_value=result) as estimate_files:
        with mock.patch.object(module.rebuild_estimate, "describe", return_value=["line one", "line two"]):
            with mock.patch("builtins.print") as print_mock:
                module.print_estimate({"paper_a.pdf", "paper_b.pdf"})

    module.get_files_to_index.assert_called_once_with(
        module.get_active_index_dir(), files_in_scope={"paper_a.pdf", "paper_b.pdf"}
    )
    # Which PDFs PaperQA must read a citation for comes from the paper list PaperQA itself is given.
    estimate_files.assert_called_once_with(
        module.settings, Path("papers"), ["new.pdf"], local=False, in_scope={"paper_a.pdf", "paper_b.pdf"}
    )
    assert print_mock.call_args_list == [
        mock.call(module.ESTIMATE_HEADING),
        mock.call("- line one"),
        mock.call("- line two"),
        mock.call(SENT_TO_OPENAI),
    ]


SENT_TO_OPENAI = "- Sent to OpenAI: the text of the PDFs being indexed"


def _print_estimate_with(module, identical, stdout=None):
    """Run print_estimate with this comparison in its estimate, and return what it printed."""
    module.get_files_to_index = mock.Mock(return_value=["new.pdf"])
    result = _rebuild_estimate(identical=identical)
    with mock.patch.object(module.rebuild_estimate, "estimate_files", return_value=result), \
            mock.patch.object(module.rebuild_estimate, "describe", return_value=["line one"]), \
            mock.patch("builtins.print", side_effect=stdout) as print_mock:
        module.print_estimate({"paper_a.pdf", "paper_b.pdf"})
    return [call.args[0] for call in print_mock.call_args_list]


@pytest.mark.parametrize("allowed, paper_list", [({"new.pdf"}, True), (set(), False)])
@pytest.mark.unit
def test_print_estimate_lists_identical_pdfs_after_the_estimate(rebuild_index_module, allowed, paper_list):
    from pdf_research_assistant.identical_pdfs import IdenticalGroup, IdenticalPdfs, describe

    rebuild_index_module.get_allowed_paths = mock.Mock(return_value=allowed)
    identical = IdenticalPdfs(groups=(IdenticalGroup(("sub/_old.pdf",), ("new.pdf",)),))

    printed = _print_estimate_with(rebuild_index_module, identical)

    heading = rebuild_index_module.ESTIMATE_HEADING
    assert printed == [heading, "- line one", SENT_TO_OPENAI, *describe(identical, paper_list)]
    assert f"    Already in the index: {Path('sub/_old.pdf')}" in printed


@pytest.mark.unit
def test_print_estimate_says_nothing_of_copies_when_there_are_none(rebuild_index_module):
    from pdf_research_assistant.identical_pdfs import IdenticalPdfs

    printed = _print_estimate_with(rebuild_index_module, IdenticalPdfs())

    assert printed == [rebuild_index_module.ESTIMATE_HEADING, "- line one", SENT_TO_OPENAI]


@pytest.mark.unit
def test_print_anyway_escapes_only_what_the_terminal_cannot_show(rebuild_index_module, monkeypatch):
    import io

    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252", newline="\n"))

    rebuild_index_module.print_anyway("caf\u00e9\\a.pdf")
    rebuild_index_module.print_anyway("caf\u00e9\\\u4e2d.pdf")
    sys.stdout.flush()

    assert raw.getvalue().decode("cp1252") == "caf\u00e9\\a.pdf\ncaf\u00e9\\\\u4e2d.pdf\n"


@pytest.mark.unit
def test_print_estimate_counts_a_saved_local_model_as_free(rebuild_index_module):
    module = rebuild_index_module

    with mock.patch.object(module.local_llm, "load_config", return_value={"model": "llama3"}):
        with mock.patch.object(
            module.rebuild_estimate, "estimate_files", return_value=_rebuild_estimate()
        ) as estimate_files:
            with mock.patch.object(module.rebuild_estimate, "describe", return_value=[]):
                with mock.patch("builtins.print"):
                    module.print_estimate({"paper_a.pdf", "paper_b.pdf"})

    assert estimate_files.call_args.kwargs["local"] is True


@pytest.mark.unit
def test_main_prints_the_estimate_before_the_rebuild_starts(rebuild_index_module):
    module = rebuild_index_module
    order = []

    async def rebuild(files_in_scope, files):
        order.append("rebuild")

    with mock.patch.object(module, "print_estimate", side_effect=lambda _files_in_scope: order.append("estimate") or ([], None)):
        with mock.patch.object(module, "async_main", side_effect=rebuild):
            with mock.patch("builtins.print"):
                assert module.main() == 0

    assert order == ["estimate", "rebuild"]


# The estimate against the usage the responses reported (#172).


def _embedding_with_usage(tokens):
    import litellm

    return litellm.EmbeddingResponse(usage=litellm.Usage(prompt_tokens=tokens, total_tokens=tokens))


def _completion_with_usage(prompt, completion):
    import litellm

    return litellm.ModelResponse(usage=litellm.Usage(prompt_tokens=prompt, completion_tokens=completion))


def _rebuild_estimate(pdfs=1, read=1, **changes):
    from pdf_research_assistant.rebuild_estimate import RebuildEstimate

    values = dict(
        pdfs=pdfs,
        read=read,
        pages=10 * pdfs,
        embedding_model="text-embedding-3-small",
        embedding_tokens=1000 * pdfs,
        embedding_cost=0.00002 * pdfs,
        citation_pdfs=pdfs,
        citation_model="gpt-4o-mini",
        citation_cost=0.0001 * pdfs,
        enrichment_model=None,
        pictures=0,
        enrichment_cost=0.0,
        seconds=90.0,
        citation_calls=1,
        citation_tokens=500 * pdfs,
        enrichment_tokens=0,
    )
    return RebuildEstimate(**(values | changes))


@pytest.mark.unit
def test_cost_counter_adds_each_responses_reported_tokens_and_a_call_to_its_kind(rebuild_index_module):
    module = rebuild_index_module
    counter = module.CostCounter(mock.Mock(lifetime_cost_usd=0.0))

    async def calls():
        await counter(_embedding_with_usage(900))
        await counter(_embedding_with_usage(100))
        await counter(_completion_with_usage(400, 50))
        token = module.enriching.set(True)
        try:
            await counter(_completion_with_usage(1200, 250))
        finally:
            module.enriching.reset(token)

    asyncio.run(calls())

    assert counter.usage == {
        "embeddings": {"calls": 2, "prompt_tokens": 1000, "completion_tokens": 0},
        "enrichment": {"calls": 1, "prompt_tokens": 1200, "completion_tokens": 250},
        "citations": {"calls": 1, "prompt_tokens": 400, "completion_tokens": 50},
    }


@pytest.mark.unit
def test_cost_counter_counts_a_call_whose_usage_gives_no_token_counts(rebuild_index_module):
    module = rebuild_index_module
    counter = module.CostCounter(mock.Mock(lifetime_cost_usd=0.0))
    response = mock.Mock(usage=mock.Mock(prompt_tokens=None, completion_tokens=None))

    asyncio.run(counter(response))

    assert counter.usage["citations"] == {"calls": 1, "prompt_tokens": 0, "completion_tokens": 0}


@pytest.mark.unit
def test_mark_started_records_the_pdf_paperqa_begins_reading(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []
    calls = []

    async def aadd(docs, path, citation=None):
        calls.append((docs, path, citation))
        return "added"

    aadd_and_mark = module.mark_started(aadd)

    result = asyncio.run(aadd_and_mark("docs", path=Path("papers").absolute() / "sub" / "a.pdf", citation="c"))

    assert result == "added"
    assert calls == [("docs", Path("papers").absolute() / "sub" / "a.pdf", "c")]
    # Kept as the paths under the PDF folder that the list of PDFs to index uses.
    assert module.run_state["started"] == ["sub/a.pdf"]


@pytest.mark.unit
def test_mark_started_finds_the_pdf_when_it_is_passed_by_position(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []

    async def aadd(docs, path):
        return None

    asyncio.run(module.mark_started(aadd)("docs", Path("papers").absolute() / "b.pdf"))

    assert module.run_state["started"] == ["b.pdf"]


@pytest.mark.unit
def test_mark_started_keeps_a_pdf_outside_the_pdf_folder_as_given(rebuild_index_module, workspace_tmp_path):
    module = rebuild_index_module
    module.run_state["started"] = []

    async def aadd(docs, path):
        return None

    asyncio.run(module.mark_started(aadd)("docs", workspace_tmp_path / "elsewhere.pdf"))

    assert module.run_state["started"] == [(workspace_tmp_path / "elsewhere.pdf").as_posix()]


@pytest.mark.unit
def test_mark_started_counts_a_pdf_whose_reading_fails(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []

    async def aadd(docs, path):
        raise RuntimeError("Incorrect API key")

    with pytest.raises(RuntimeError):
        asyncio.run(module.mark_started(aadd)("docs", Path("papers").absolute() / "a.pdf"))

    # A failed PDF may still have made paid calls before its error.
    assert module.run_state["started"] == ["a.pdf"]


@pytest.mark.unit
def test_mark_started_leaves_out_a_pdf_cancelled_before_any_answer(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []

    async def aadd(docs, path):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(module.mark_started(aadd)("docs", Path("papers").absolute() / "a.pdf"))

    assert module.run_state["started"] == []


@pytest.mark.unit
def test_mark_started_counts_a_cancelled_pdf_once_one_of_its_calls_was_answered(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []
    counter = module.CostCounter(mock.Mock(lifetime_cost_usd=0.0))

    async def aadd(docs, path):
        await counter(_completion_with_usage(400, 50))
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(module.mark_started(aadd)("docs", Path("papers").absolute() / "a.pdf"))

    assert module.run_state["started"] == ["a.pdf"]


@pytest.mark.unit
def test_mark_started_counts_a_pdf_once_however_many_of_its_calls_are_answered(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []
    counter = module.CostCounter(mock.Mock(lifetime_cost_usd=0.0))

    async def aadd(docs, path):
        await counter(_completion_with_usage(400, 50))
        await counter(_embedding_with_usage(900))

    asyncio.run(module.mark_started(aadd)("docs", Path("papers").absolute() / "a.pdf"))

    assert module.run_state["started"] == ["a.pdf"]


@pytest.mark.unit
def test_cost_counter_puts_no_pdf_down_as_started_for_a_call_outside_any_reading(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []
    counter = module.CostCounter(mock.Mock(lifetime_cost_usd=0.0))

    asyncio.run(counter(_embedding_with_usage(900)))

    assert module.run_state["started"] == []


@pytest.mark.unit
def test_a_pdf_turned_away_by_a_stop_is_not_started(rebuild_index_module, workspace_tmp_path, monkeypatch):
    import anyio

    _stop_file(workspace_tmp_path, monkeypatch, exists=True)
    module = rebuild_index_module
    module.run_state["started"] = []
    aadd_and_mark = module.mark_started(mock.AsyncMock())

    async def original(rel_file_path, semaphore):
        async with semaphore:
            await aadd_and_mark("docs", Path("papers").absolute() / rel_file_path)

    asyncio.run(module.stop_between_pdfs(original)(anyio.Path("a.pdf"), anyio.Semaphore(1)))

    assert module.run_state["started"] == []


@pytest.mark.unit
def test_main_marks_pdfs_started_only_while_the_directory_index_is_built(rebuild_index_module):
    from paperqa.docs import Docs

    original = Docs.aadd
    seen = []

    async def build(settings, build):
        seen.append(Docs.aadd)

    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=build)

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    assert seen[0] is not original
    assert Docs.aadd is original


@pytest.mark.unit
def test_main_puts_paperqas_reading_back_when_the_build_fails(rebuild_index_module):
    from paperqa.docs import Docs

    original = Docs.aadd
    rebuild_index_module.get_directory_index = mock.AsyncMock(side_effect=ExceptionGroup("x", [ValueError("bad")]))

    with mock.patch("builtins.print"):
        asyncio.run(rebuild_index_module.async_main())

    assert Docs.aadd is original


@pytest.mark.unit
def test_paperqas_process_file_still_reads_each_pdf_with_docs_aadd_by_its_path():
    import inspect

    from paperqa.agents import search
    from paperqa.docs import Docs

    assert "tmp_docs.aadd(" in inspect.getsource(search.process_file)
    assert search.Docs is Docs
    assert list(inspect.signature(Docs.aadd).parameters)[:2] == ["self", "path"]


@pytest.mark.unit
def test_started_files_keeps_only_the_pdfs_to_index_that_started(rebuild_index_module):
    module = rebuild_index_module
    # PaperQA starts every PDF in scope, and skips one the index already holds.
    module.run_state["started"] = ["old.pdf", "new.pdf"]

    assert module.started_files(["new.pdf", "unstarted.pdf"]) == ["new.pdf"]


@pytest.mark.unit
def test_the_estimate_made_before_the_run_is_kept_when_every_pdf_started(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = ["a.pdf", "b.pdf"]
    before = _rebuild_estimate(pdfs=2)

    with mock.patch.object(module.rebuild_estimate, "estimate_files") as estimate_files:
        assert module.estimate_started(["a.pdf", "b.pdf"], before) is before

    estimate_files.assert_not_called()


@pytest.mark.unit
def test_the_estimate_is_worked_out_again_for_only_the_pdfs_that_started(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = ["a.pdf"]
    again = _rebuild_estimate(pdfs=1)

    with mock.patch.object(module.rebuild_estimate, "estimate_files", return_value=again) as estimate_files:
        assert module.estimate_started(["a.pdf", "b.pdf"], _rebuild_estimate(pdfs=2)) is again

    estimate_files.assert_called_once_with(module.settings, Path("papers"), ["a.pdf"], local=False)


@pytest.mark.unit
def test_an_estimate_that_cannot_be_worked_out_again_is_left_out(rebuild_index_module):
    module = rebuild_index_module
    module.run_state["started"] = []

    with mock.patch.object(module.rebuild_estimate, "estimate_files", side_effect=OSError("gone")):
        with mock.patch("builtins.print") as print_mock:
            assert module.estimate_started(["a.pdf"], _rebuild_estimate()) is None

    print_mock.assert_called_once_with(f"{module.ESTIMATE_AGAIN_FAILED} gone")


@pytest.mark.unit
def test_estimate_record_keeps_each_parts_tokens_and_cost(rebuild_index_module):
    record = rebuild_index_module.estimate_record(_rebuild_estimate(pdfs=2))

    assert record == {
        "pdfs": 2,
        "embeddings": {"tokens": 2000, "cost": pytest.approx(0.00004)},
        "citations": {"tokens": 1000, "cost": pytest.approx(0.0002)},
        "enrichment": {"tokens": 0, "cost": 0.0},
    }


@pytest.mark.unit
def test_estimate_record_leaves_the_tokens_unknown_when_no_pdf_could_be_read(rebuild_index_module):
    record = rebuild_index_module.estimate_record(
        _rebuild_estimate(pdfs=2, read=0, embedding_cost=None, citation_cost=None)
    )

    assert record["embeddings"] == {"tokens": None, "cost": None}
    assert record["citations"] == {"tokens": None, "cost": None}


@pytest.mark.unit
def test_estimate_record_of_nothing_to_index_is_all_zero(rebuild_index_module):
    record = rebuild_index_module.estimate_record(
        _rebuild_estimate(pdfs=0, read=0, embedding_tokens=0, citation_tokens=0, embedding_cost=0.0, citation_cost=0.0)
    )

    assert record["embeddings"] == {"tokens": 0, "cost": 0.0}


@pytest.mark.unit
def test_estimate_record_of_no_estimate_is_none(rebuild_index_module):
    assert rebuild_index_module.estimate_record(None) is None


@pytest.mark.unit
def test_report_costs_writes_and_prints_the_comparison(rebuild_index_module, workspace_tmp_path, monkeypatch):
    module = rebuild_index_module
    cost_file = workspace_tmp_path / "rebuild.cost.json"
    monkeypatch.setenv(module.rebuild_client.COST_ENV, str(cost_file))
    costs = {"embeddings": 0.00002, "enrichment": 0.0, "citations": 0.0001}
    usage = module.rebuild_client.empty_usage() | {
        "embeddings": {"calls": 1, "prompt_tokens": 950, "completion_tokens": 0}
    }

    with mock.patch("builtins.print") as print_mock:
        module.report_costs(costs, usage, _rebuild_estimate())

    comparison = {"usage": usage, "estimate": module.estimate_record(_rebuild_estimate())}
    assert json.loads(cost_file.read_text(encoding="utf-8")) == costs | comparison
    assert print_mock.call_args_list == [
        mock.call(module.rebuild_client.describe_cost(costs)),
        mock.call(module.rebuild_client.format_comparison(costs, comparison)),
    ]


def _run_main(module, workspace_tmp_path, monkeypatch, files, before, again, rebuild):
    """Run the rebuild's main with the PDFs to index, the estimates made, and PaperQA's build faked."""
    cost_file = workspace_tmp_path / "rebuild.cost.json"
    monkeypatch.setenv(module.rebuild_client.COST_ENV, str(cost_file))
    module.get_files_to_index = mock.Mock(return_value=files)
    module.get_indexed_doc_count = mock.Mock(return_value=1)
    search_module = sys.modules["paperqa.agents.search"]

    async def build(**kwargs):
        await rebuild(**kwargs)

    search_module.get_directory_index = mock.AsyncMock(side_effect=build)
    module.get_directory_index = search_module.get_directory_index
    # PaperQA's reading of a PDF, which async_main wraps to mark the PDF as started.
    from paperqa.docs import Docs

    monkeypatch.setattr(Docs, "aadd", _read_pdf)
    estimates = [before] if again is None else [before, again]
    with mock.patch.object(module.rebuild_estimate, "estimate_files", side_effect=estimates) as estimate_files:
        with mock.patch.object(module.rebuild_estimate, "describe", return_value=[]):
            with mock.patch("builtins.print"):
                code = module.main()
    return code, estimate_files, json.loads(cost_file.read_text(encoding="utf-8"))


async def _paperqa_starts(paths, stop=None, fail_after=None):
    """Do what PaperQA's build does: pass each PDF in scope to process_file, which embeds only a new one.

    async_main has swapped the stop check in as process_file, around the fake one the fixture gave it.
    """
    import anyio

    search_module = sys.modules["paperqa.agents.search"]
    semaphore = anyio.Semaphore(1)
    for number, (path, new) in enumerate(paths):
        if fail_after is not None and number == fail_after:
            raise RuntimeError("a PDF could not be parsed")
        await search_module.process_file(anyio.Path(path), semaphore=semaphore, new=new, stop=stop)


# PDFs whose reading raises, as a PDF does when OpenAI turns its first call away.
FAILING_PDFS = {"fails.pdf"}


async def _read_pdf(docs, path, **kwargs):
    """Stand in for PaperQA's Docs.aadd: one embedding call, or an error for a PDF that fails."""
    import anyio
    from lmi.cost_tracker import GLOBAL_COST_TRACKER

    if Path(path).name in FAILING_PDFS:
        raise RuntimeError("Incorrect API key provided")
    # Waiting for OpenAI's answer, which is where a PDF is cancelled when another PDF's error ends the build.
    await anyio.sleep(0)
    GLOBAL_COST_TRACKER.lifetime_cost_usd += 0.00002
    await GLOBAL_COST_TRACKER._callbacks[-1](_embedding_with_usage(950))


async def _process_file(rel_file_path, semaphore, new, stop=None):
    """Do what PaperQA's process_file does: take a turn, check the index, and read only a new PDF."""
    from paperqa.docs import Docs

    async with semaphore:
        # PaperQA then checks whether the index already holds the PDF, which does not wait once the index's file
        # list has been read, so the PDF begins reading straight away.
        if new:
            await Docs().aadd(path=Path("papers").absolute() / str(rel_file_path))
        if stop is not None:
            stop.write_text("stop", encoding="utf-8")


@pytest.mark.unit
def test_with_one_pdf_already_indexed_only_the_new_one_is_estimated_and_compared(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    module = rebuild_index_module
    _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    sys.modules["paperqa.agents.search"].process_file = _process_file
    before = _rebuild_estimate(pdfs=1)

    code, estimate_files, record = _run_main(
        module,
        workspace_tmp_path,
        monkeypatch,
        # The list of PDFs to index leaves out old.pdf, which the index already holds.
        ["new.pdf"],
        before,
        None,
        lambda **kwargs: _paperqa_starts([("old.pdf", False), ("new.pdf", True)]),
    )

    assert code == 0
    estimate_files.assert_called_once_with(
        module.settings, Path("papers"), ["new.pdf"], local=False, in_scope={"paper_a.pdf", "paper_b.pdf"}
    )
    assert record["estimate"] == module.estimate_record(before)
    assert record["estimate"]["pdfs"] == 1
    assert record["usage"]["embeddings"] == {"calls": 1, "prompt_tokens": 950, "completion_tokens": 0}


@pytest.mark.unit
def test_a_stopped_rebuild_compares_only_the_pdfs_it_started(rebuild_index_module, workspace_tmp_path, monkeypatch):
    module = rebuild_index_module
    stop = _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    sys.modules["paperqa.agents.search"].process_file = _process_file
    again = _rebuild_estimate(pdfs=1)

    code, estimate_files, record = _run_main(
        module,
        workspace_tmp_path,
        monkeypatch,
        ["a.pdf", "b.pdf"],
        _rebuild_estimate(pdfs=2),
        again,
        # A stop is asked for while a.pdf is indexed, so b.pdf is not started.
        lambda **kwargs: _paperqa_starts([("a.pdf", True), ("b.pdf", True)], stop=stop),
    )

    assert code == module.rebuild_client.STOPPED_EXIT_CODE
    assert estimate_files.call_args_list[1] == mock.call(module.settings, Path("papers"), ["a.pdf"], local=False)
    assert record["estimate"] == module.estimate_record(again)
    assert record["usage"]["embeddings"]["calls"] == 1


@pytest.mark.unit
def test_a_failed_rebuild_compares_only_the_pdfs_it_started(rebuild_index_module, workspace_tmp_path, monkeypatch):
    module = rebuild_index_module
    _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    sys.modules["paperqa.agents.search"].process_file = _process_file
    again = _rebuild_estimate(pdfs=1)

    code, estimate_files, record = _run_main(
        module,
        workspace_tmp_path,
        monkeypatch,
        ["a.pdf", "b.pdf"],
        _rebuild_estimate(pdfs=2),
        again,
        lambda **kwargs: _paperqa_starts([("a.pdf", True), ("b.pdf", True)], fail_after=1),
    )

    assert code == module.rebuild_client.FAILED_EXIT_CODE
    assert estimate_files.call_args_list[1] == mock.call(module.settings, Path("papers"), ["a.pdf"], local=False)
    assert record["estimate"] == module.estimate_record(again)


@pytest.mark.unit
def test_a_pdf_cancelled_as_its_turn_comes_after_another_failed_is_not_started(
    rebuild_index_module, workspace_tmp_path, monkeypatch
):
    """#178: PaperQA runs every PDF in one task group. When one PDF's error leaves the concurrency limit, the
    next PDF takes its turn and begins reading, and the group cancels it while it waits for its first answer."""
    import anyio

    module = rebuild_index_module
    _stop_file(workspace_tmp_path, monkeypatch, exists=False)
    search_module = sys.modules["paperqa.agents.search"]
    search_module.process_file = _process_file
    again = _rebuild_estimate(pdfs=1)

    async def paperqa_build(**kwargs):
        semaphore = anyio.Semaphore(1)
        async with anyio.create_task_group() as group:
            for path in ("fails.pdf", "next.pdf"):
                group.start_soon(search_module.process_file, anyio.Path(path), semaphore, True)

    code, estimate_files, record = _run_main(
        module, workspace_tmp_path, monkeypatch, ["fails.pdf", "next.pdf"], _rebuild_estimate(pdfs=2), again, paperqa_build
    )

    assert code == module.rebuild_client.FAILED_EXIT_CODE
    assert module.run_state["started"] == ["fails.pdf"]
    assert estimate_files.call_args_list[1] == mock.call(module.settings, Path("papers"), ["fails.pdf"], local=False)
    assert record["estimate"] == module.estimate_record(again)
    assert record["usage"]["embeddings"]["calls"] == 0


@pytest.mark.unit
def test_print_estimate_returns_the_pdfs_and_the_estimate_for_the_comparison(rebuild_index_module):
    module = rebuild_index_module
    module.get_files_to_index = mock.Mock(return_value=["new.pdf"])
    result = _rebuild_estimate()

    with mock.patch.object(module.rebuild_estimate, "estimate_files", return_value=result):
        with mock.patch("builtins.print"):
            assert module.print_estimate({"paper_a.pdf", "paper_b.pdf"}) == (["new.pdf"], result)


@pytest.fixture
def rebuild_with_libraries(rebuild_index_module, workspace_tmp_path):
    """Two libraries: papers (from the environment, last chosen in the app) and Course B."""
    libraries = rebuild_index_module.libraries
    (workspace_tmp_path / "Course B").mkdir()
    first = rebuild_index_module.FIRST_LIBRARY
    with mock.patch.object(libraries, "LIBRARIES_PATH", workspace_tmp_path / "libraries.json"):
        course_b = libraries.add("Course B", str(workspace_tmp_path / "Course B"), "", first, workspace_tmp_path / "index")
        libraries.switch("papers", first)
        with mock.patch.object(rebuild_index_module.asyncio, "run") as asyncio_run, \
                mock.patch.object(rebuild_index_module, "print_estimate", return_value=([], None)):
            yield SimpleNamespace(module=rebuild_index_module, course_b=course_b, asyncio_run=asyncio_run)


def _rebuild(fake, argv):
    with mock.patch("builtins.print") as print_mock:
        exit_code = fake.module.main(argv)
    for call in fake.asyncio_run.call_args_list:
        call.args[0].close()
    return exit_code, [str(call.args[0]) for call in print_mock.call_args_list]


@pytest.mark.unit
def test_rebuild_library_flag_rebuilds_that_librarys_index_and_says_so_first(rebuild_with_libraries):
    fake = rebuild_with_libraries
    course_b_settings = mock.Mock(name="course b settings")
    fake.module.build_settings.return_value = course_b_settings

    exit_code, printed = _rebuild(fake, ["--library", "course b"])

    assert exit_code == 0
    assert printed[0] == "Library: Course B"
    fake.module.use_library.assert_called_once_with(fake.course_b)
    assert fake.module.settings is course_b_settings
    assert fake.module.PAPER_DIR == fake.course_b.paper_dir
    fake.asyncio_run.assert_called_once()


@pytest.mark.unit
def test_rebuild_without_the_flag_uses_the_library_last_chosen_in_the_app(rebuild_with_libraries):
    fake = rebuild_with_libraries

    exit_code, printed = _rebuild(fake, [])

    assert exit_code == 0
    assert printed[0] == "Library: papers"
    fake.module.use_library.assert_not_called()


@pytest.mark.unit
def test_rebuild_unknown_library_lists_the_libraries_and_exits_with_an_error(rebuild_with_libraries):
    fake = rebuild_with_libraries

    exit_code, printed = _rebuild(fake, ["--library", "Course C"])

    assert exit_code == 2
    assert printed == ["There is no library called “Course C”.", "Libraries:\n- papers (last chosen in the app)\n- Course B"]
    fake.asyncio_run.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["--estimate"], "--estimate"),
        (["--libary", "Course B"], "--libary Course B"),
        (["--library", "Course B", "--estimate"], "--estimate"),
        (["Course B"], "Course B"),
    ],
)
@pytest.mark.unit
def test_rebuild_stops_at_an_argument_it_does_not_know(rebuild_with_libraries, capsys, argv, named):
    """#227: a mistyped option was ignored, and the paid rebuild started anyway."""
    fake = rebuild_with_libraries

    with pytest.raises(SystemExit) as stopped:
        fake.module.main(argv)

    assert stopped.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.startswith("usage: pdf-research-rebuild")
    assert f"unrecognized arguments: {named}" in output.err
    fake.module.use_library.assert_not_called()
    fake.module.print_estimate.assert_not_called()
    fake.asyncio_run.assert_not_called()


@pytest.mark.unit
def test_rebuild_reads_its_arguments_from_the_command_line(rebuild_with_libraries):
    fake = rebuild_with_libraries

    with mock.patch.object(sys, "argv", ["pdf-research-rebuild", "--library", "Course B"]):
        exit_code, printed = _rebuild(fake, None)

    assert exit_code == 0
    assert printed[0] == "Library: Course B"


# A PDF folder that does not exist or cannot be reached (#188). PaperQA would index nothing, and remove every PDF
# from an index it already has.


@pytest.mark.unit
def test_main_stops_before_the_estimate_when_the_pdf_folder_is_missing(rebuild_with_libraries, workspace_tmp_path):
    fake = rebuild_with_libraries
    fake.module.PAPER_DIR = workspace_tmp_path / "nowhere"

    exit_code, printed = _rebuild(fake, [])

    assert exit_code == fake.module.rebuild_client.NO_FOLDER_EXIT_CODE == 5
    assert printed[0] == "Library: papers"
    assert str(workspace_tmp_path / "nowhere") in printed[1]
    assert printed[2:] == [fake.module.NOTHING_CHANGED_NOTE]
    fake.module.print_estimate.assert_not_called()
    fake.asyncio_run.assert_not_called()


@pytest.mark.unit
def test_main_checks_the_pdf_folder_of_the_library_it_was_given(rebuild_with_libraries):
    fake = rebuild_with_libraries
    fake.course_b.paper_dir.rmdir()

    exit_code, printed = _rebuild(fake, ["--library", "Course B"])

    assert exit_code == 5
    assert printed[0] == "Library: Course B"
    assert str(fake.course_b.paper_dir) in printed[1]
    fake.asyncio_run.assert_not_called()


@pytest.mark.unit
def test_main_rebuilds_a_library_whose_folder_is_there_when_the_last_chosen_ones_is_missing(
    rebuild_with_libraries, workspace_tmp_path
):
    fake = rebuild_with_libraries
    fake.module.PAPER_DIR = workspace_tmp_path / "nowhere"

    exit_code, _printed = _rebuild(fake, ["--library", "Course B"])

    assert exit_code == 0
    fake.asyncio_run.assert_called_once()


@pytest.mark.unit
def test_main_builds_nothing_when_the_pdf_folder_goes_missing_during_the_estimate(rebuild_with_libraries):
    fake = rebuild_with_libraries

    def estimate_then_unplug(_files_in_scope):
        fake.course_b.paper_dir.rmdir()
        return [], None

    fake.module.print_estimate.side_effect = estimate_then_unplug

    exit_code, printed = _rebuild(fake, ["--library", "Course B"])

    assert exit_code == 5
    assert str(fake.course_b.paper_dir) in printed[1]
    fake.asyncio_run.assert_not_called()


# A PDF folder that is there but holds no PDF a rebuild would index (#212). PaperQA would remove every PDF from an
# index it already has.


def _printed_before_stopping(fake, argv=()):
    exit_code, printed = _rebuild(fake, list(argv))
    assert exit_code == fake.module.rebuild_client.NO_PDFS_EXIT_CODE == 6
    assert printed[-1] == fake.module.NOTHING_CHANGED_NOTE
    fake.asyncio_run.assert_not_called()
    return printed


@pytest.mark.unit
def test_main_stops_before_the_estimate_when_no_listed_pdf_is_in_the_folder(rebuild_with_libraries):
    fake = rebuild_with_libraries
    fake.module.get_files_in_scope = mock.Mock(return_value=set())
    fake.module.get_missing_listed_files = mock.Mock(return_value=["paper_a.pdf", "paper_b.pdf"])

    printed = _printed_before_stopping(fake)

    assert printed[:3] == ["Library: papers", "NOT IN FOLDER: paper_a.pdf", "NOT IN FOLDER: paper_b.pdf"]
    # The message comes after the rows, so a long list doesn't push it out of the end of the log the page shows.
    assert printed[3].startswith("None of the 2 PDFs in the paper list is in the PDF folder “papers”")
    assert len(printed) == 5
    fake.module.get_files_in_scope.assert_called_once_with(Path("papers"))
    fake.module.print_estimate.assert_not_called()


@pytest.mark.unit
def test_main_stops_before_the_estimate_when_there_is_no_paper_list_and_the_folder_has_no_pdfs(
    rebuild_with_libraries,
):
    fake = rebuild_with_libraries
    fake.module.get_files_in_scope = mock.Mock(return_value=set())
    fake.module.get_allowed_paths = mock.Mock(return_value=set())
    fake.module.saved_scope = mock.Mock(return_value=("manifest", False))

    printed = _printed_before_stopping(fake)

    assert len(printed) == 3
    assert printed[1].startswith("There are no PDFs in the PDF folder “papers”")
    assert "Search subfolders" in printed[1]
    fake.module.print_estimate.assert_not_called()


@pytest.mark.unit
def test_main_looks_for_pdfs_in_the_folder_of_the_library_it_was_given(rebuild_with_libraries):
    fake = rebuild_with_libraries
    fake.module.get_allowed_paths = mock.Mock(return_value=set())
    fake.module.get_files_in_scope = mock.Mock(return_value=set())

    printed = _printed_before_stopping(fake, ["--library", "Course B"])

    fake.module.get_files_in_scope.assert_called_once_with(fake.course_b.paper_dir)
    assert str(fake.course_b.paper_dir) in printed[1]


@pytest.mark.unit
def test_main_builds_nothing_when_the_pdfs_go_missing_during_the_estimate(rebuild_with_libraries):
    fake = rebuild_with_libraries
    fake.module.get_files_in_scope = mock.Mock(side_effect=[{"paper_a.pdf"}, set()])
    fake.module.get_missing_listed_files = mock.Mock(return_value=["paper_a.pdf", "paper_b.pdf"])

    _printed_before_stopping(fake)

    fake.module.print_estimate.assert_called_once_with({"paper_a.pdf"})


@pytest.mark.unit
def test_main_rebuilds_when_only_some_listed_pdfs_are_missing(rebuild_with_libraries):
    fake = rebuild_with_libraries
    fake.module.get_files_in_scope = mock.Mock(return_value={"paper_a.pdf"})

    exit_code, _printed = _rebuild(fake, [])

    assert exit_code == 0
    fake.asyncio_run.assert_called_once()


# Run in a fresh process: imports the rebuild, then makes the embedding model PaperQA makes for each PDF, and counts
# what LiteLLM fetched from the internet, which it never gets here as the fetch is faked.
PRICE_LIST_PROBE = """
import json
import httpx

fetches = []
def no_fetch(url, *args, **kwargs):
    fetches.append(str(url))
    raise httpx.ConnectError("no network in the tests")
httpx.get = no_fetch

import os
import pdf_research_assistant.rebuild
from lmi.embeddings import LiteLLMEmbeddingModel

model = LiteLLMEmbeddingModel(name="text-embedding-3-small")
print(json.dumps({"fetched": fetches, "env": os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP"), "ndim": model.ndim}))
"""


@pytest.mark.integration
def test_the_rebuild_never_fetches_litellms_price_list_for_each_pdf(tmp_path):
    """lmi looks up the embedding model's size in LiteLLM's price list each time PaperQA makes the model, which is
    once per PDF, and LiteLLM fetches the list from the internet each time unless told to use its own copy. On a
    network where the fetch first waits on IPv6 addresses that never answer, that cost about 20 seconds a PDF (#260).
    Importing LiteLLM fetched it too, once."""
    env = {key: value for key, value in os.environ.items() if key != "LITELLM_LOCAL_MODEL_COST_MAP"}
    env |= {
        "PAPER_DIR": str(tmp_path),
        "INDEX_DIR": str(tmp_path / "index"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
    }

    completed = subprocess.run(
        [sys.executable, "-c", PRICE_LIST_PROBE], env=env, capture_output=True, text=True, timeout=300
    )

    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result == {"fetched": [], "env": "True", "ndim": 1536}
