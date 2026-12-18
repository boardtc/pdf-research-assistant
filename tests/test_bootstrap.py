import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
# The real PaperQA classes, kept before the fixtures below swap the paperqa modules for stand-ins.
from paperqa.settings import ParsingSettings as RealParsingSettings
from paperqa.settings import Settings as RealSettings

from helpers import write_files_zip

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _CaptureConfig:
    # PaperQA's own defaults, for the settings build_settings leaves alone.
    embedding_config = None
    enrichment_llm_config = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _CaptureSettings(_CaptureConfig):
    def get_index_name(self):
        # How the real name follows the PDF folder is tested in test_index_folders.py and test_libraries_app.py.
        return "pqa_index_test"


def _write_files_zip(index_dir: Path, shard_name: str, payload: dict) -> None:
    shard_dir = index_dir / shard_name
    write_files_zip(shard_dir, payload)
    _write_texts(shard_dir, payload)


def _write_texts(shard_dir: Path, payload: dict) -> None:
    """Put a stored text in the index for each PDF in its file list, as PaperQA does for those it indexed."""
    (shard_dir / "docs").mkdir(exist_ok=True)
    for status in set(payload.values()) - {"ERROR"}:
        (shard_dir / "docs" / f"{status}.zip").touch()


@pytest.fixture
def bootstrap_module(workspace_tmp_path):
    paperqa_module = ModuleType("paperqa")
    paperqa_settings_module = ModuleType("paperqa.settings")
    # build_settings swaps in the app's paper list reader here (#160).
    paperqa_agents_module = ModuleType("paperqa.agents")
    paperqa_search_module = ModuleType("paperqa.agents.search")
    dotenv_module = ModuleType("dotenv")

    paperqa_module.Settings = _CaptureSettings
    paperqa_settings_module.AgentSettings = _CaptureConfig
    paperqa_settings_module.IndexSettings = _CaptureConfig
    paperqa_settings_module.ParsingSettings = _CaptureConfig
    paperqa_settings_module.AnswerSettings = _CaptureConfig

    # Mock dotenv loading so importing bootstrap does not depend on the local shell state.
    dotenv_module.load_dotenv = mock.Mock(name="load_dotenv")

    paper_dir = workspace_tmp_path / "papers"
    paper_dir.mkdir()
    env = {
        "PAPER_DIR": str(paper_dir),
        "INDEX_DIR": str(workspace_tmp_path / "index"),
        "MANIFEST_PATH": str(workspace_tmp_path / "manifest.csv"),
    }
    with mock.patch.dict(
        os.environ,
        env,
        clear=False,
    ):
        with mock.patch.dict(
            sys.modules,
            {
                "paperqa": paperqa_module,
                "paperqa.settings": paperqa_settings_module,
                "paperqa.agents": paperqa_agents_module,
                "paperqa.agents.search": paperqa_search_module,
                "dotenv": dotenv_module,
                "pdf_research_assistant.pdf_parser": ModuleType("pdf_research_assistant.pdf_parser"),
            },
        ):
            sys.modules["pdf_research_assistant.pdf_parser"].parse_pdf_with_fallback = mock.Mock(
                name="parse_pdf_with_fallback"
            )
            sys.modules.pop("pdf_research_assistant.bootstrap", None)
            from pdf_research_assistant import libraries

            # Keep libraries in the test folder too, read when bootstrap is imported.
            with mock.patch.object(libraries, "LIBRARIES_PATH", workspace_tmp_path / "libraries.json"):
                module = importlib.import_module("pdf_research_assistant.bootstrap")
                # Point the saved sidebar choices at an empty test folder, so a real saved file never leaks in.
                with mock.patch.object(
                    module.saved_settings, "SETTINGS_PATH", workspace_tmp_path / "saved_settings.json"
                ):
                    yield module
            sys.modules.pop("pdf_research_assistant.bootstrap", None)


@pytest.mark.unit
def test_bootstrap_loads_only_the_projects_own_env_file(bootstrap_module):
    bootstrap_module.load_dotenv.assert_called_once_with(PROJECT_ROOT / ".env")


@pytest.fixture
def copy_in_a_project(tmp_path):
    """A copy of the project inside another project that has a `.env`, as a worktree is, and a way to run code in it."""
    outer = tmp_path / "outer"
    copy = outer / "worktrees" / "copy"
    shutil.copytree(
        PROJECT_ROOT / "src" / "pdf_research_assistant",
        copy / "src" / "pdf_research_assistant",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (outer / ".env").write_text("OPENAI_API_KEY=outer-key\nPAPER_DIR=outer-papers\n", encoding="utf-8")
    env = {name: value for name, value in os.environ.items() if name not in {
        "OPENAI_API_KEY", "PAPER_DIR", "INDEX_DIR", "MANIFEST_PATH", "PYTHON_DOTENV_DISABLED", "LITELLM_MODE",
    }}
    env["PYTHONPATH"] = str(copy / "src")

    def run(*command, **extra):
        result = subprocess.run(
            [sys.executable, *command], cwd=copy, env={**env, **extra}, capture_output=True, text=True, timeout=300
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    return SimpleNamespace(folder=copy, run=run)


@pytest.mark.integration
def test_importing_bootstrap_ignores_an_env_file_in_a_folder_above_the_project(copy_in_a_project):
    # A script, because python-dotenv then searches up from bootstrap.py's own folder.
    script = copy_in_a_project.folder / "check.py"
    script.write_text(
        "import os\n"
        "try:\n"
        "    import pdf_research_assistant.bootstrap\n"
        "except RuntimeError as exc:\n"
        "    print(exc)\n"
        "print(os.getenv('OPENAI_API_KEY'))\n",
        encoding="utf-8",
    )

    output = copy_in_a_project.run(str(script)).splitlines()

    assert output[-2].startswith("PAPER_DIR is not set")
    assert output[-1] == "None"


@pytest.mark.integration
def test_litellm_does_not_load_an_env_file_from_a_folder_above_the_project(copy_in_a_project):
    # LiteLLM loads a .env of its own accord when imported. Under `python -c`, a debugger or coverage the search
    # starts from the current folder.
    code = "import os, pdf_research_assistant, litellm; print(os.getenv('OPENAI_API_KEY'), os.getenv('PAPER_DIR'))"

    assert copy_in_a_project.run("-c", code).splitlines()[-1] == "None None"


@pytest.mark.integration
def test_importing_bootstrap_reads_the_projects_own_env_file_and_keeps_variables_already_set(copy_in_a_project):
    (copy_in_a_project.folder / ".env").write_text(
        "OPENAI_API_KEY=own-key\nPAPER_DIR=own-papers\nINDEX_DIR=own-index\n", encoding="utf-8"
    )
    code = (
        "import os; from pdf_research_assistant import bootstrap as b;"
        "print(os.getenv('OPENAI_API_KEY'), b.ENV_PAPER_DIR, b.ENV_INDEX_DIR)"
    )

    output = copy_in_a_project.run("-c", code, INDEX_DIR="set-index")

    assert output.splitlines()[-1] == "own-key own-papers set-index"


@pytest.mark.unit
def test_sanitize_proxy_environment_leaves_environment_unchanged_when_no_proxy_variables_are_set(bootstrap_module):
    with mock.patch.dict(os.environ, {}, clear=True):
        bootstrap_module.sanitize_proxy_environment()

    assert "HTTP_PROXY" not in os.environ
    assert "HTTPS_PROXY" not in os.environ
    assert "ALL_PROXY" not in os.environ


@pytest.mark.unit
def test_sanitize_proxy_environment_keeps_proxy_when_value_is_not_a_loopback_blackhole(bootstrap_module):
    with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://proxy.example.com:8080"}, clear=True):
        bootstrap_module.sanitize_proxy_environment()
        assert os.environ["HTTP_PROXY"] == "http://proxy.example.com:8080"


@pytest.mark.unit
def test_sanitize_proxy_environment_removes_http_proxy_when_it_points_at_loopback_port_9(bootstrap_module):
    with mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9"}, clear=True):
        bootstrap_module.sanitize_proxy_environment()

    assert "HTTP_PROXY" not in os.environ


@pytest.mark.unit
def test_sanitize_proxy_environment_removes_https_proxy_when_it_points_at_loopback_port_9(bootstrap_module):
    with mock.patch.dict(os.environ, {"HTTPS_PROXY": "http://localhost:9"}, clear=True):
        bootstrap_module.sanitize_proxy_environment()

    assert "HTTPS_PROXY" not in os.environ


@pytest.mark.unit
def test_sanitize_proxy_environment_removes_all_proxy_when_it_points_at_loopback_port_9(bootstrap_module):
    with mock.patch.dict(os.environ, {"ALL_PROXY": "http://[::1]:9"}, clear=True):
        bootstrap_module.sanitize_proxy_environment()

    assert "ALL_PROXY" not in os.environ


@pytest.mark.unit
def test_env_path_returns_expanded_env_value_when_variable_is_set(bootstrap_module):
    env = {"TEST_PATH_VAR": "~/docs"}
    expected = Path("/tmp/test-user/docs")
    if sys.platform == "win32":
        env["USERPROFILE"] = r"C:\Users\TestUser"
        expected = Path(r"C:\Users\TestUser\docs")
    else:
        env["HOME"] = "/tmp/test-user"

    with mock.patch.dict(os.environ, env, clear=True):
        result = bootstrap_module.env_path("TEST_PATH_VAR")

    assert result == expected


@pytest.mark.unit
def test_env_path_returns_default_when_variable_is_missing_and_default_is_provided(bootstrap_module, workspace_tmp_path):
    default_path = workspace_tmp_path / "fallback"

    with mock.patch.dict(os.environ, {}, clear=True):
        result = bootstrap_module.env_path("TEST_PATH_VAR", default=default_path)

    assert result == default_path


@pytest.mark.unit
def test_env_path_raises_config_error_when_variable_is_missing_and_required_is_true(bootstrap_module):
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="TEST_PATH_VAR is not set. Configure it in .env or your environment"):
            bootstrap_module.env_path("TEST_PATH_VAR", required=True)


@pytest.mark.unit
def test_env_path_raises_basic_error_when_variable_is_missing_and_no_default_or_required_flag_is_given(
    bootstrap_module,
):
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="TEST_PATH_VAR is not set."):
            bootstrap_module.env_path("TEST_PATH_VAR")


@pytest.mark.unit
def test_manifest_exists_returns_true_when_manifest_file_exists(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\npaper.pdf\n", encoding="utf-8")

    assert bootstrap_module.manifest_exists(manifest_path) is True


@pytest.mark.unit
def test_load_allowed_manifest_paths_returns_empty_set_when_manifest_file_is_missing(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "missing.csv"

    assert bootstrap_module.load_allowed_manifest_paths(manifest_path) == set()


@pytest.mark.unit
def test_load_allowed_manifest_paths_loads_a_single_manifest_path_in_normalized_form(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\npaper.pdf\n", encoding="utf-8")

    assert bootstrap_module.load_allowed_manifest_paths(manifest_path) == {"paper.pdf"}


@pytest.mark.unit
def test_load_allowed_manifest_paths_normalizes_slashes_to_a_stable_relative_form(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\nfolder/paper.pdf\n", encoding="utf-8")

    assert bootstrap_module.load_allowed_manifest_paths(manifest_path) == {"folder/paper.pdf"}


@pytest.mark.unit
def test_load_allowed_manifest_paths_skips_rows_without_file_location_values(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\n\npaper.pdf\n", encoding="utf-8")

    assert bootstrap_module.load_allowed_manifest_paths(manifest_path) == {"paper.pdf"}


@pytest.mark.unit
def test_get_allowed_paths_returns_manifest_paths_for_current_configuration(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\nfolder/paper.pdf\n", encoding="utf-8")

    assert bootstrap_module.get_allowed_paths(manifest_path) == {"folder/paper.pdf"}


@pytest.mark.unit
def test_normalize_relative_pdf_path_converts_backslashes_to_forward_slashes(bootstrap_module):
    result = bootstrap_module.normalize_relative_pdf_path(r"folder\paper.pdf")

    assert result == "folder/paper.pdf"


@pytest.mark.unit
def test_use_manifest_returns_true_when_manifest_contains_at_least_one_allowed_path(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\npaper.pdf\n", encoding="utf-8")

    assert bootstrap_module.use_manifest(manifest_path) is True


@pytest.mark.unit
def test_normalize_file_location_strips_paper_dir_prefix_from_absolute_path(bootstrap_module):
    paper_dir = Path(r"C:\papers")

    result = bootstrap_module.normalize_file_location(Path(r"C:\papers\folder\paper.pdf"), paper_dir=paper_dir)

    assert result == "folder/paper.pdf"


@pytest.mark.unit
def test_normalize_file_location_preserves_relative_path_when_paper_dir_prefix_is_not_present(bootstrap_module):
    result = bootstrap_module.normalize_file_location("folder/paper.pdf", paper_dir=Path(r"C:\papers"))

    assert result == "folder/paper.pdf"


@pytest.mark.unit
def test_only_manifest_allows_pdf_when_manifest_is_not_configured(bootstrap_module):
    # Mock manifest lookup so this test exercises the "all PDFs allowed" branch directly.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.only_manifest("folder/paper.pdf") is True


@pytest.mark.unit
def test_only_manifest_rejects_non_pdf_when_manifest_is_not_configured(bootstrap_module):
    # Mock manifest lookup so this test exercises the extension filter branch directly.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.only_manifest("folder/paper.txt") is False


@pytest.mark.unit
def test_only_manifest_allows_path_present_in_manifest_when_manifest_scope_is_enabled(bootstrap_module):
    # Mock manifest lookup so this test exercises the relative-path membership branch directly.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"folder/paper.pdf"}):
        # Mock the configured paper root so normalization strips the shared prefix before matching.
        with mock.patch.object(bootstrap_module, "PAPER_DIR", Path(r"C:\papers")):
            assert bootstrap_module.only_manifest(Path(r"C:\papers\folder\paper.pdf")) is True


@pytest.mark.unit
def test_only_manifest_rejects_path_absent_from_manifest_when_manifest_scope_is_enabled(bootstrap_module):
    # Mock manifest lookup so this test exercises the negative membership branch directly.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"folder/paper.pdf"}):
        # Mock the configured paper root so normalization strips the shared prefix before matching.
        with mock.patch.object(bootstrap_module, "PAPER_DIR", Path(r"C:\papers")):
            assert bootstrap_module.only_manifest(Path(r"C:\papers\folder\other.pdf")) is False


@pytest.mark.unit
def test_get_indexed_doc_count_returns_zero_when_index_directory_does_not_exist(bootstrap_module, workspace_tmp_path):
    assert bootstrap_module.get_indexed_doc_count(workspace_tmp_path / "missing-index") == 0


@pytest.mark.unit
def test_get_indexed_doc_count_ignores_unreadable_index_files_and_continues_scanning(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    bad_shard = index_dir / "bad"
    bad_shard.mkdir(parents=True)
    (bad_shard / "files.zip").write_bytes(b"not-a-valid-archive")
    _write_files_zip(index_dir, "good", {"paper.pdf": "OK"})

    # Mock manifest lookup so valid documents remain in scope while the unreadable shard is skipped.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_indexed_doc_count_skips_entries_marked_as_failed_documents(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(
        index_dir,
        "one",
        {
            "paper.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID,
            "kept.pdf": "OK",
        },
    )

    # Mock manifest lookup so this test focuses on failed-entry filtering rather than manifest scoping.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_indexed_doc_count_counts_all_normalized_documents_when_manifest_scope_is_disabled(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"paper_a.pdf": "OK", "paper_b.pdf": "OK"})

    # Mock manifest lookup with an empty set so every valid PDF is counted.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 2


@pytest.mark.unit
def test_get_indexed_doc_count_counts_only_documents_present_in_allowed_manifest_paths(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"keep.pdf": "OK", "drop.pdf": "OK"})

    # Mock manifest lookup so only the whitelisted document remains in scope.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"keep.pdf"}):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_indexed_doc_count_deduplicates_same_document_seen_in_multiple_index_files(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"paper.pdf": "OK"})
    _write_files_zip(index_dir, "two", {"paper.pdf": "OK"})

    # Mock manifest lookup with an empty set so duplicate handling is the only thing under test.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_indexed_doc_count_leaves_out_the_saved_answers_beside_the_indexes(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"paper.pdf": "OK"})
    # PaperQA's index of past answers lists each answer by its id, not a PDF.
    _write_files_zip(index_dir, "answers", {"0d58b702-3574-4986-a214-0d522b233a18": "hash"})

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_active_index_dir_returns_current_settings_shard_path(bootstrap_module, workspace_tmp_path):
    fake_settings = SimpleNamespace(
        agent=SimpleNamespace(index=SimpleNamespace(index_directory=workspace_tmp_path / "index", name=None)),
        get_index_name=mock.Mock(return_value="pqa_index_active"),
    )

    result = bootstrap_module.get_active_index_dir(fake_settings)

    assert result == workspace_tmp_path / "index" / "pqa_index_active"
    fake_settings.get_index_name.assert_called_once_with()


@pytest.mark.unit
def test_get_active_index_dir_uses_the_name_given_to_paperqa(bootstrap_module, workspace_tmp_path):
    fake_settings = SimpleNamespace(
        agent=SimpleNamespace(index=SimpleNamespace(index_directory=workspace_tmp_path, name="pqa_index_kept")),
        get_index_name=mock.Mock(return_value="pqa_index_other"),
    )

    assert bootstrap_module.get_active_index_dir(fake_settings) == workspace_tmp_path / "pqa_index_kept"


@pytest.mark.unit
def test_get_files_to_index_does_not_read_the_folder_again_when_given_what_it_holds(bootstrap_module, workspace_tmp_path):
    with mock.patch.object(bootstrap_module, "get_files_in_scope") as read_folder:
        files = bootstrap_module.get_files_to_index(
            workspace_tmp_path / "none", workspace_tmp_path, files_in_scope={"a.pdf"}
        )

    assert files == ["a.pdf"]
    read_folder.assert_not_called()


@pytest.mark.unit
def test_get_indexed_doc_count_normalizes_absolute_indexed_paths_before_manifest_comparison(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    paper_dir = workspace_tmp_path / "papers"
    absolute_path = str(paper_dir / "folder" / "paper.pdf")
    _write_files_zip(index_dir, "one", {absolute_path: "OK"})

    # Mock the configured paper root so normalization strips the shared prefix before matching.
    with mock.patch.object(bootstrap_module, "PAPER_DIR", paper_dir):
        # Mock manifest lookup so the test can assert on normalized matching only.
        with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"folder/paper.pdf"}):
            assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_indexed_doc_count_returns_zero_when_every_indexed_entry_is_failed_or_out_of_scope(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(
        index_dir,
        "one",
        {
            "failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID,
            "out_of_scope.pdf": "OK",
        },
    )

    # Mock manifest lookup so the remaining successful document is explicitly out of scope.
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"keep.pdf"}):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 0


@pytest.mark.unit
def test_get_indexed_doc_count_reads_direct_files_zip_when_index_dir_is_a_single_active_shard(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index" / "active"
    _write_files_zip(index_dir, "", {"paper.pdf": "OK"})

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_failed_files_returns_empty_list_when_index_directory_does_not_exist(
    bootstrap_module, workspace_tmp_path
):
    assert bootstrap_module.get_failed_files(workspace_tmp_path / "missing-index") == []


@pytest.mark.unit
def test_get_failed_files_ignores_unreadable_index_files_and_continues_scanning(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    bad_shard = index_dir / "bad"
    bad_shard.mkdir(parents=True)
    (bad_shard / "files.zip").write_bytes(b"not-a-valid-archive")
    _write_files_zip(index_dir, "good", {"failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID})

    assert bootstrap_module.get_failed_files(index_dir) == ["failed.pdf"]


@pytest.mark.unit
def test_get_failed_files_collects_failed_file_locations_from_index_payloads(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(
        index_dir,
        "one",
        {"failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID, "ok.pdf": "OK"},
    )

    assert bootstrap_module.get_failed_files(index_dir) == ["failed.pdf"]


@pytest.mark.unit
def test_get_failed_files_reads_direct_files_zip_when_index_dir_is_a_single_active_shard(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index" / "active"
    _write_files_zip(index_dir, "", {"failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID})

    assert bootstrap_module.get_failed_files(index_dir) == ["failed.pdf"]


@pytest.mark.unit
def test_get_failed_files_skips_successfully_indexed_documents(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"ok.pdf": "OK"})

    assert bootstrap_module.get_failed_files(index_dir) == []


@pytest.mark.unit
def test_get_failed_files_deduplicates_repeated_failed_file_locations(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID})
    _write_files_zip(index_dir, "two", {"failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID})

    assert bootstrap_module.get_failed_files(index_dir) == ["failed.pdf"]


@pytest.mark.unit
def test_get_failed_files_returns_failed_file_locations_in_sorted_order(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(
        index_dir,
        "one",
        {
            "zeta.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID,
            "alpha.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID,
        },
    )

    assert bootstrap_module.get_failed_files(index_dir) == ["alpha.pdf", "zeta.pdf"]


@pytest.mark.unit
def test_build_settings_uses_shared_model_name_for_llm_summary_and_agent_llm(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    index_dir = workspace_tmp_path / "index"
    manifest_path = workspace_tmp_path / "manifest.csv"

    # Mock module-level paths so build_settings uses test-owned directories instead of imported defaults.
    with mock.patch.multiple(
        bootstrap_module,
        PAPER_DIR=paper_dir,
        INDEX_DIR=index_dir,
        MANIFEST_PATH=manifest_path,
    ):
        # Mock manifest existence so the settings object includes the manifest path branch.
        with mock.patch.object(bootstrap_module, "manifest_exists", return_value=True):
            settings = bootstrap_module.build_settings()

    assert settings.llm == bootstrap_module.MODEL_NAME
    assert settings.summary_llm == bootstrap_module.MODEL_NAME
    assert settings.agent.agent_llm == bootstrap_module.MODEL_NAME
    assert settings.agent.index.paper_directory == paper_dir
    assert settings.agent.index.index_directory == index_dir
    assert settings.agent.index.files_filter is bootstrap_module.only_manifest


@pytest.mark.unit
def test_build_settings_uses_custom_pdf_parser_with_fallback(bootstrap_module):
    settings = bootstrap_module.build_settings()

    assert settings.parsing.parse_pdf is bootstrap_module.parse_pdf_with_fallback


@pytest.mark.unit
def test_build_settings_draws_pictures_sharper_than_paperqa_does(bootstrap_module):
    settings = bootstrap_module.build_settings()

    assert bootstrap_module.PICTURE_DPI == 150
    assert settings.parsing.reader_config == {"chunk_chars": 5000, "overlap": 250, "dpi": 150}


@pytest.mark.unit
def test_the_chunk_size_and_overlap_built_with_are_paperqas_own():
    assert RealParsingSettings().reader_config == {"chunk_chars": 5000, "overlap": 250}


@pytest.mark.unit
def test_picture_sharpness_leaves_the_index_name_alone():
    """Existing indexes stay in use: PaperQA does not name an index after the picture sharpness."""
    plain = RealSettings()
    sharper = RealSettings(parsing=RealParsingSettings(reader_config={"chunk_chars": 5000, "overlap": 250, "dpi": 150}))

    assert sharper.get_index_name() == plain.get_index_name()


@pytest.mark.unit
def test_build_settings_uses_manifest_path_when_manifest_exists(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"

    # Mock module-level paths so the produced settings object is easy to assert against.
    with mock.patch.multiple(bootstrap_module, MANIFEST_PATH=manifest_path):
        # Mock manifest existence so build_settings follows the explicit manifest branch.
        with mock.patch.object(bootstrap_module, "manifest_exists", return_value=True):
            settings = bootstrap_module.build_settings()

    assert settings.agent.index.manifest_file == manifest_path


@pytest.mark.unit
def test_build_settings_omits_manifest_path_when_manifest_does_not_exist(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"

    # Mock module-level paths so the produced settings object is easy to assert against.
    with mock.patch.multiple(bootstrap_module, MANIFEST_PATH=manifest_path):
        # Mock manifest existence so build_settings follows the no-manifest branch.
        with mock.patch.object(bootstrap_module, "manifest_exists", return_value=False):
            settings = bootstrap_module.build_settings()

    assert settings.agent.index.manifest_file is None


@pytest.mark.unit
def test_get_model_settings_uses_the_hosted_model_when_no_local_llm_is_saved(bootstrap_module):
    with mock.patch.object(bootstrap_module.local_llm, "load_config", return_value=None):
        name, config = bootstrap_module.get_model_settings()

    assert name == bootstrap_module.MODEL_NAME
    # The rate limits come from the chosen profile, which build_settings applies.
    assert config == {}


@pytest.mark.unit
def test_get_model_settings_uses_the_saved_local_llm(bootstrap_module):
    saved = {"provider": "ollama", "address": "http://localhost:11434", "model": "llama3.2"}
    with mock.patch.object(bootstrap_module.local_llm, "load_config", return_value=saved):
        name, config = bootstrap_module.get_model_settings()

    assert name == "ollama/llama3.2"
    assert config["model_list"][0]["litellm_params"]["api_base"] == "http://localhost:11434"
    assert "rate_limit" not in config


@pytest.mark.unit
def test_build_settings_sends_all_three_model_roles_to_the_saved_local_llm(bootstrap_module):
    saved = {"provider": "ollama", "address": "http://localhost:11434", "model": "llama3.2"}
    with mock.patch.object(bootstrap_module.local_llm, "load_config", return_value=saved):
        settings = bootstrap_module.build_settings()

    assert settings.llm == settings.summary_llm == settings.agent.agent_llm == "ollama/llama3.2"
    configs = [settings.llm_config, settings.summary_llm_config, settings.agent.agent_llm_config]
    assert all(config["model_list"][0]["model_name"] == "ollama/llama3.2" for config in configs)
    # Each role gets its own copy, so changing one, as exhaustive mode does, leaves the others alone.
    assert len({id(config) for config in configs}) == 3


@pytest.mark.unit
def test_build_settings_points_the_embedding_and_picture_models_at_the_saved_local_servers(bootstrap_module):
    local = {"provider": "ollama", "address": "http://localhost:11434", "model": "embedder"}
    bootstrap_module.saved_settings.save_value("embedding", local)
    bootstrap_module.saved_settings.save_value("enrichment_llm", local | {"model": "llava"})
    bootstrap_module.saved_settings.save_value("chunk_chars", 20000)

    settings = bootstrap_module.build_settings()

    assert settings.embedding == "ollama/embedder"
    assert settings.parsing.enrichment_llm == "ollama/llava"
    # Fitted after the saved chunk size is on the settings, whatever order they are saved in.
    assert settings.embedding_config["model_list"][0]["litellm_params"]["num_ctx"] >= 20000 / 3


@pytest.mark.unit
def test_build_settings_gives_an_ollama_answer_model_room_for_its_passages(bootstrap_module):
    saved = {"provider": "ollama", "address": "http://localhost:11434", "model": "llama3.2"}
    with mock.patch.object(bootstrap_module.local_llm, "load_config", return_value=saved):
        settings = bootstrap_module.build_settings()

    for config in (settings.llm_config, settings.summary_llm_config, settings.agent.agent_llm_config):
        assert config["model_list"][0]["litellm_params"]["num_ctx"] == 8192


@pytest.mark.unit
def test_build_settings_applies_the_default_rate_profile_to_each_model_role(bootstrap_module):
    settings = bootstrap_module.build_settings()

    profile = bootstrap_module.rate_profiles.get_profile(bootstrap_module.rate_profiles.DEFAULT_PROFILE)
    expected = {
        "rate_limit": {bootstrap_module.MODEL_NAME: f"{profile.tokens_per_minute} per 1 minute"},
        "request_limit": {bootstrap_module.MODEL_NAME: f"{profile.requests_per_minute} per 1 minute"},
    }
    assert settings.llm_config == settings.summary_llm_config == settings.agent.agent_llm_config == expected
    assert settings.answer.max_concurrent_requests == profile.requests_at_once


@pytest.mark.unit
def test_build_settings_applies_the_saved_rate_profile_over_the_default(bootstrap_module):
    bootstrap_module.saved_settings.save_value("rate_profile", "Low limits")

    settings = bootstrap_module.build_settings()

    profile = bootstrap_module.rate_profiles.get_profile("Low limits")
    assert settings.summary_llm_config["rate_limit"] == {
        bootstrap_module.MODEL_NAME: f"{profile.tokens_per_minute} per 1 minute"
    }
    assert settings.answer.max_concurrent_requests == profile.requests_at_once


@pytest.mark.unit
def test_build_settings_applies_the_profile_to_a_saved_local_llm(bootstrap_module):
    saved = {"provider": "ollama", "address": "http://localhost:11434", "model": "llama3.2"}
    with mock.patch.object(bootstrap_module.local_llm, "load_config", return_value=saved):
        settings = bootstrap_module.build_settings()

    assert set(settings.summary_llm_config["rate_limit"]) == {"ollama/llama3.2"}
    assert settings.summary_llm_config["model_list"][0]["model_name"] == "ollama/llama3.2"


@pytest.mark.unit
def test_build_settings_applies_the_choices_saved_in_the_sidebar(bootstrap_module):
    with mock.patch.object(bootstrap_module.saved_settings, "apply") as apply_saved:
        settings = bootstrap_module.build_settings()

    apply_saved.assert_called_once_with(settings)


@pytest.mark.unit
def test_build_settings_applies_a_saved_preset_with_a_number_changed_afterwards_on_top(bootstrap_module):
    bootstrap_module.saved_settings.save_value("evidence_k", 7)
    bootstrap_module.saved_settings.save_value("quality_preset", "Fast")

    settings = bootstrap_module.build_settings()

    # Saved before the preset in the file, but still applied after it.
    assert settings.answer.evidence_k == 7
    assert settings.answer.answer_max_sources == 3
    assert settings.agent.agent_type == "fake"


# The scope settings: whether the paper list is used and whether subfolders are searched.


def _write_manifest(workspace_tmp_path, *paths):
    manifest_path = workspace_tmp_path / "manifest.csv"
    manifest_path.write_text("file_location\n" + "\n".join(paths) + "\n", encoding="utf-8")
    return manifest_path


@pytest.mark.unit
def test_the_paper_list_and_subfolders_are_in_scope_unless_saved_otherwise(bootstrap_module):
    assert bootstrap_module.saved_scope() == ("manifest", True)


@pytest.mark.unit
def test_saved_scope_reads_the_saved_sidebar_choices(bootstrap_module):
    bootstrap_module.saved_settings.save_value("manifest_scope", "all")
    bootstrap_module.saved_settings.save_value("recurse_subdirectories", False)

    assert bootstrap_module.saved_scope() == ("all", False)


@pytest.mark.unit
def test_get_allowed_paths_follows_the_saved_choice_to_leave_out_the_paper_list(bootstrap_module, workspace_tmp_path):
    manifest_path = _write_manifest(workspace_tmp_path, "a.pdf")
    bootstrap_module.saved_settings.save_value("manifest_scope", "all")

    assert bootstrap_module.get_allowed_paths(manifest_path) == set()
    assert bootstrap_module.use_manifest(manifest_path) is False


@pytest.mark.unit
def test_get_allowed_paths_leaves_out_pdfs_in_subfolders_when_they_are_not_searched(bootstrap_module, workspace_tmp_path):
    manifest_path = _write_manifest(workspace_tmp_path, "a.pdf", "sub/b.pdf")
    bootstrap_module.saved_settings.save_value("recurse_subdirectories", False)

    assert bootstrap_module.get_allowed_paths(manifest_path) == {"a.pdf"}


@pytest.mark.unit
def test_manifest_paths_in_scope_can_be_asked_for_choices_that_are_not_saved(bootstrap_module, workspace_tmp_path):
    manifest_path = _write_manifest(workspace_tmp_path, "a.pdf", "sub/b.pdf")

    assert bootstrap_module.manifest_paths_in_scope("manifest", True, manifest_path) == {"a.pdf", "sub/b.pdf"}
    assert bootstrap_module.manifest_paths_in_scope("manifest", False, manifest_path) == {"a.pdf"}
    assert bootstrap_module.manifest_paths_in_scope("all", True, manifest_path) == set()


@pytest.mark.unit
def test_get_indexed_doc_count_leaves_out_pdfs_in_subfolders_when_they_are_not_searched(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"a.pdf": "OK", r"sub\b.pdf": "OK"})
    bootstrap_module.saved_settings.save_value("recurse_subdirectories", False)

    assert bootstrap_module.get_indexed_doc_count(index_dir) == 1


@pytest.mark.unit
def test_get_indexed_doc_count_counts_subfolders_when_they_are_searched(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"a.pdf": "OK", r"sub\b.pdf": "OK"})

    assert bootstrap_module.get_indexed_doc_count(index_dir) == 2


@pytest.mark.unit
def test_get_indexed_doc_count_counts_all_pdfs_when_the_paper_list_is_left_out(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"a.pdf": "OK", "b.pdf": "OK"})
    _write_manifest(workspace_tmp_path, "a.pdf")
    bootstrap_module.saved_settings.save_value("manifest_scope", "all")

    with mock.patch.object(bootstrap_module, "MANIFEST_PATH", workspace_tmp_path / "manifest.csv"):
        assert bootstrap_module.get_indexed_doc_count(index_dir) == 2


@pytest.mark.unit
def test_build_settings_searches_subfolders_unless_saved_otherwise(bootstrap_module):
    assert bootstrap_module.build_settings().agent.index.recurse_subdirectories is True


@pytest.mark.unit
def test_build_settings_applies_the_saved_scope_to_paperqa_s_index_settings(bootstrap_module, workspace_tmp_path):
    manifest_path = workspace_tmp_path / "manifest.csv"
    bootstrap_module.saved_settings.save_value("manifest_scope", "all")
    bootstrap_module.saved_settings.save_value("recurse_subdirectories", False)

    with mock.patch.multiple(bootstrap_module, MANIFEST_PATH=manifest_path):
        with mock.patch.object(bootstrap_module, "manifest_exists", return_value=True):
            settings = bootstrap_module.build_settings()

    assert settings.agent.index.manifest_file is None
    assert settings.agent.index.recurse_subdirectories is False


@pytest.mark.unit
def test_get_index_entries_lists_every_entry_including_failed_ones_whatever_the_scope(
    bootstrap_module, workspace_tmp_path
):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "one", {"a.pdf": "OK", r"sub\b.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID})
    _write_files_zip(index_dir, "two", {"c.pdf": "OK"})
    bootstrap_module.saved_settings.save_value("recurse_subdirectories", False)

    assert bootstrap_module.get_index_entries(index_dir) == {"a.pdf", "sub/b.pdf", "c.pdf"}


# A listed PDF whose stored text is missing (#231)


@pytest.fixture
def index_missing_a_text(bootstrap_module, workspace_tmp_path):
    """Yield an index of two PDFs and one that failed, with lost.pdf's text missing. All three are in the folder."""
    folder = workspace_tmp_path / "index" / "one"
    entries = {"kept.pdf": "hash-k", "lost.pdf": "hash-l", "failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID}
    _write_files_zip(folder.parent, "one", entries)
    (folder / "docs" / "hash-l.zip").unlink()
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        yield folder


@pytest.mark.unit
def test_files_without_text_are_those_listed_as_indexed_with_no_stored_text(bootstrap_module, index_missing_a_text):
    files = {"kept.pdf": "hash-k", "lost.pdf": "hash-l", "failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID}

    assert bootstrap_module.files_without_text(index_missing_a_text, files) == {"lost.pdf"}


@pytest.mark.unit
def test_files_without_text_are_all_the_indexed_ones_when_the_folder_of_texts_is_missing(
    bootstrap_module, index_missing_a_text
):
    shutil.rmtree(index_missing_a_text / "docs")

    files = {"kept.pdf": "hash-k", "failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID}
    assert bootstrap_module.files_without_text(index_missing_a_text, files) == {"kept.pdf"}


@pytest.mark.unit
def test_a_pdf_without_its_text_counts_as_not_indexed_everywhere(bootstrap_module, index_missing_a_text):
    in_scope = {"kept.pdf", "lost.pdf", "failed.pdf"}
    papers = index_missing_a_text.parent

    assert bootstrap_module.get_indexed_doc_count(index_missing_a_text) == 1
    assert bootstrap_module.get_index_entries(index_missing_a_text) == {"kept.pdf", "failed.pdf"}
    assert bootstrap_module.get_unindexed_files(index_missing_a_text, papers, in_scope) == ["lost.pdf"]
    assert bootstrap_module.get_files_to_index(index_missing_a_text, papers, in_scope) == ["failed.pdf", "lost.pdf"]
    assert bootstrap_module.get_failed_files(index_missing_a_text) == ["failed.pdf"]


@pytest.mark.unit
def test_a_pdf_without_its_text_is_not_among_those_still_searched_out_of_scope(bootstrap_module, index_missing_a_text):
    assert bootstrap_module.get_out_of_scope_files(index_missing_a_text, index_missing_a_text, {"x.pdf"}) == ["kept.pdf"]


@pytest.mark.unit
def test_get_index_entries_skips_unreadable_index_files(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    (index_dir / "bad").mkdir(parents=True)
    (index_dir / "bad" / "files.zip").write_bytes(b"not-a-valid-archive")
    _write_files_zip(index_dir, "good", {"a.pdf": "OK"})

    assert bootstrap_module.get_index_entries(index_dir) == {"a.pdf"}


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        ({"a.pdf": "ERROR", "sub/b.pdf": "ERROR"}, 2),
        ({"a.pdf": "ERROR", "b.pdf": "ok"}, 0),
        ({"a.pdf": "ok"}, 0),
        ({}, 0),
    ],
)
@pytest.mark.unit
def test_count_when_every_pdf_failed_is_zero_unless_the_index_holds_only_failures(
    bootstrap_module, workspace_tmp_path, entries, expected
):
    index_dir = workspace_tmp_path / "pqa_index_1"
    index_dir.mkdir()
    write_files_zip(index_dir, entries)
    _write_texts(index_dir, entries)

    assert bootstrap_module.count_when_every_pdf_failed(index_dir) == expected


@pytest.mark.unit
def test_count_when_every_pdf_failed_is_zero_when_there_is_no_index(bootstrap_module, workspace_tmp_path):
    assert bootstrap_module.count_when_every_pdf_failed(workspace_tmp_path / "missing") == 0


@pytest.mark.unit
def test_get_index_entries_is_empty_when_there_is_no_index(bootstrap_module, workspace_tmp_path):
    assert bootstrap_module.get_index_entries(workspace_tmp_path / "missing") == set()


def _make_papers(paper_dir: Path, *names: str) -> None:
    for name in names:
        path = paper_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-1.4")


@pytest.mark.unit
def test_get_unindexed_files_lists_every_pdf_in_the_folder_and_its_subfolders_when_there_is_no_index(
    bootstrap_module, workspace_tmp_path
):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "b.pdf", "sub/a.PDF", "notes.txt")

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_unindexed_files(workspace_tmp_path / "missing-index", paper_dir) == [
            "b.pdf",
            "sub/a.PDF",
        ]


@pytest.mark.unit
def test_get_unindexed_files_leaves_out_pdfs_the_index_lists_failed_ones_included(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "kept.pdf", "failed.pdf", "sub/kept.pdf", "new.pdf")
    index_dir = workspace_tmp_path / "index" / "pqa_index_x"
    index_dir.mkdir(parents=True)
    # PaperQA lists files by their path under the PDF folder, with Windows separators on Windows.
    entries = {"kept.pdf": "OK", "failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID, r"sub\kept.pdf": "OK"}
    write_files_zip(index_dir, entries)
    _write_texts(index_dir, entries)

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_unindexed_files(index_dir, paper_dir) == ["new.pdf"]


@pytest.mark.unit
def test_get_unindexed_files_looks_only_at_pdfs_the_manifest_lists(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "listed.pdf", "sub/listed.pdf", "unlisted.pdf")

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"listed.pdf", "sub/listed.pdf"}):
        assert bootstrap_module.get_unindexed_files(workspace_tmp_path / "index", paper_dir) == [
            "listed.pdf",
            "sub/listed.pdf",
        ]


@pytest.mark.unit
def test_get_unindexed_files_skips_an_unreadable_index_file_list(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "paper.pdf")
    index_dir = workspace_tmp_path / "index" / "pqa_index_x"
    index_dir.mkdir(parents=True)
    (index_dir / "files.zip").write_bytes(b"not-a-valid-archive")

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_unindexed_files(index_dir, paper_dir) == ["paper.pdf"]


@pytest.mark.unit
def test_get_files_to_index_lists_new_pdfs_and_failed_ones_still_in_scope(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "kept.pdf", "failed.pdf", "new.pdf")
    index_dir = workspace_tmp_path / "index" / "pqa_index_x"
    index_dir.mkdir(parents=True)
    failed = bootstrap_module.FAILED_DOCUMENT_ADD_ID
    # gone.pdf failed once and has since left the folder, so a rebuild does not retry it.
    entries = {"kept.pdf": "OK", "failed.pdf": failed, "gone.pdf": failed}
    write_files_zip(index_dir, entries)
    _write_texts(index_dir, entries)

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_files_to_index(index_dir, paper_dir) == ["failed.pdf", "new.pdf"]


@pytest.mark.unit
def test_get_files_to_index_is_empty_when_the_pdf_folder_does_not_exist(bootstrap_module, workspace_tmp_path):
    assert bootstrap_module.get_files_to_index(workspace_tmp_path / "index", workspace_tmp_path / "missing") == []


@pytest.mark.unit
def test_get_unindexed_files_is_empty_when_the_pdf_folder_does_not_exist(bootstrap_module, workspace_tmp_path):
    assert bootstrap_module.get_unindexed_files(workspace_tmp_path / "index", workspace_tmp_path / "missing") == []


@pytest.mark.unit
def test_get_unindexed_files_reads_the_manifest_once_however_many_pdfs_there_are(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "a.pdf", "b.pdf", "c.pdf")

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()) as allowed:
        bootstrap_module.get_unindexed_files(workspace_tmp_path / "index", paper_dir)

    allowed.assert_called_once_with()


@pytest.mark.unit
def test_get_unindexed_files_leaves_out_subfolders_when_they_are_not_searched(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "top.pdf", "sub/deeper.pdf")

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()), \
            mock.patch.object(bootstrap_module, "saved_scope", return_value=("all", False)):
        assert bootstrap_module.get_unindexed_files(workspace_tmp_path / "index", paper_dir) == ["top.pdf"]


@pytest.mark.unit
def test_build_settings_keeps_the_index_synced_with_the_folder_so_a_rebuild_removes_pdfs_out_of_scope(
    bootstrap_module,
):
    """The out-of-scope warning tells the user a rebuild removes those PDFs; PaperQA does so only with this on.

    PaperQA turns it on by default (checked in test_settings_groups), so build_settings must not turn it off.
    """
    index = bootstrap_module.build_settings().agent.index

    assert "sync_with_paper_directory" not in vars(index)


@pytest.mark.unit
def test_get_out_of_scope_files_lists_indexed_pdfs_in_subfolders_once_they_are_not_searched(
    bootstrap_module, workspace_tmp_path
):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "top.pdf", "sub/deeper.pdf")
    index_dir = workspace_tmp_path / "index"
    # PaperQA lists files by their path under the PDF folder, with Windows separators on Windows.
    _write_files_zip(index_dir, "pqa_index_x", {"top.pdf": "OK", r"sub\deeper.pdf": "OK"})

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()), \
            mock.patch.object(bootstrap_module, "saved_scope", return_value=("all", False)):
        assert bootstrap_module.get_out_of_scope_files(index_dir / "pqa_index_x", paper_dir) == ["sub/deeper.pdf"]


@pytest.mark.unit
def test_get_out_of_scope_files_is_empty_while_every_indexed_pdf_is_in_scope(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "top.pdf", "sub/deeper.pdf", "new.pdf")
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "pqa_index_x", {"top.pdf": "OK", r"sub\deeper.pdf": "OK"})

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()), \
            mock.patch.object(bootstrap_module, "saved_scope", return_value=("all", True)):
        assert bootstrap_module.get_out_of_scope_files(index_dir / "pqa_index_x", paper_dir) == []


@pytest.mark.unit
def test_get_out_of_scope_files_lists_indexed_pdfs_the_paper_list_leaves_out(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "listed.pdf", "unlisted.pdf")
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "pqa_index_x", {"listed.pdf": "OK", "unlisted.pdf": "OK"})

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value={"listed.pdf"}), \
            mock.patch.object(bootstrap_module, "saved_scope", return_value=("manifest", True)):
        assert bootstrap_module.get_out_of_scope_files(index_dir / "pqa_index_x", paper_dir) == ["unlisted.pdf"]


@pytest.mark.unit
def test_get_out_of_scope_files_lists_indexed_pdfs_no_longer_in_the_folder(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "kept.pdf")
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "pqa_index_x", {"kept.pdf": "OK", "deleted.pdf": "OK"})

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_out_of_scope_files(index_dir / "pqa_index_x", paper_dir) == ["deleted.pdf"]


@pytest.mark.unit
def test_get_out_of_scope_files_leaves_out_pdfs_that_failed_to_index(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "top.pdf", "sub/failed.pdf")
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(
        index_dir, "pqa_index_x", {"top.pdf": "OK", r"sub\failed.pdf": bootstrap_module.FAILED_DOCUMENT_ADD_ID}
    )

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()), \
            mock.patch.object(bootstrap_module, "saved_scope", return_value=("all", False)):
        assert bootstrap_module.get_out_of_scope_files(index_dir / "pqa_index_x", paper_dir) == []


@pytest.mark.unit
def test_get_out_of_scope_files_skips_an_unreadable_index_file_list(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "paper.pdf")
    index_dir = workspace_tmp_path / "index" / "pqa_index_x"
    index_dir.mkdir(parents=True)
    (index_dir / "files.zip").write_bytes(b"not-a-valid-archive")

    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=set()):
        assert bootstrap_module.get_out_of_scope_files(index_dir, paper_dir) == []


@pytest.mark.unit
def test_get_out_of_scope_files_is_empty_when_there_is_no_index(bootstrap_module, workspace_tmp_path):
    paper_dir = workspace_tmp_path / "papers"
    _make_papers(paper_dir, "paper.pdf")

    assert bootstrap_module.get_out_of_scope_files(workspace_tmp_path / "missing", paper_dir) == []


@pytest.mark.unit
def test_get_out_of_scope_files_is_empty_when_the_pdf_folder_does_not_exist(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    _write_files_zip(index_dir, "pqa_index_x", {"a.pdf": "OK"})

    assert bootstrap_module.get_out_of_scope_files(index_dir / "pqa_index_x", workspace_tmp_path / "missing") == []


def _second_library(bootstrap_module, workspace_tmp_path, paper_list=""):
    folder = workspace_tmp_path / "module b"
    (folder / "week 1" / "reading").mkdir(parents=True)
    return bootstrap_module.libraries.add(
        "Module B", str(folder), paper_list, bootstrap_module.FIRST_LIBRARY, bootstrap_module.ENV_INDEX_DIR
    )


@pytest.mark.unit
def test_first_start_makes_the_env_setup_the_library_using_the_existing_index(bootstrap_module, workspace_tmp_path):
    assert bootstrap_module.LIBRARY == bootstrap_module.FIRST_LIBRARY
    assert bootstrap_module.PAPER_DIR == workspace_tmp_path / "papers"
    assert bootstrap_module.INDEX_DIR == workspace_tmp_path / "index"
    assert bootstrap_module.MANIFEST_PATH == workspace_tmp_path / "manifest.csv"
    assert not (workspace_tmp_path / "libraries.json").exists()
    assert not (workspace_tmp_path / "index").exists()


@pytest.mark.unit
def test_importing_reads_the_library_in_use(bootstrap_module, workspace_tmp_path):
    library = _second_library(bootstrap_module, workspace_tmp_path)
    sys.modules.pop("pdf_research_assistant.bootstrap", None)

    module = importlib.import_module("pdf_research_assistant.bootstrap")

    assert module.LIBRARY == library
    assert module.PAPER_DIR == workspace_tmp_path / "module b"
    assert module.INDEX_DIR == workspace_tmp_path / "index" / "libraries" / "Module B"
    assert module.MANIFEST_PATH is None


@pytest.mark.unit
def test_build_settings_for_a_library_uses_its_folder_paper_list_and_index(bootstrap_module, workspace_tmp_path):
    listed = workspace_tmp_path / "b.csv"
    listed.write_text("file_location\nweek 1/reading/a.pdf\n", encoding="utf-8")
    library = _second_library(bootstrap_module, workspace_tmp_path, str(listed))

    settings = bootstrap_module.build_settings(library)

    index = settings.agent.index
    assert index.paper_directory == library.paper_dir
    assert index.manifest_file == listed
    assert index.index_directory == workspace_tmp_path / "index" / "libraries" / "Module B"
    assert index.files_filter(library.paper_dir / "week 1" / "reading" / "a.pdf")
    assert not index.files_filter(library.paper_dir / "week 1" / "other.pdf")


@pytest.mark.unit
def test_build_settings_for_a_library_without_paper_list_takes_every_pdf(bootstrap_module, workspace_tmp_path):
    library = _second_library(bootstrap_module, workspace_tmp_path)

    settings = bootstrap_module.build_settings(library)

    assert settings.agent.index.manifest_file is None
    assert settings.agent.index.files_filter(library.paper_dir / "week 1" / "reading" / "a.pdf")
    assert not settings.agent.index.files_filter(library.paper_dir / "notes.txt")


@pytest.mark.unit
def test_use_library_points_every_lookup_at_that_library(bootstrap_module, workspace_tmp_path):
    library = _second_library(bootstrap_module, workspace_tmp_path)
    (library.paper_dir / "week 1" / "reading" / "a.pdf").write_bytes(b"%PDF")
    (workspace_tmp_path / "papers" / "first.pdf").write_bytes(b"%PDF")
    (workspace_tmp_path / "manifest.csv").write_text("file_location\nfirst.pdf\n", encoding="utf-8")
    assert bootstrap_module.get_allowed_paths() == {"first.pdf"}

    bootstrap_module.use_library(library)

    assert bootstrap_module.LIBRARY == library
    assert bootstrap_module.get_allowed_paths() == set()
    assert bootstrap_module.get_unindexed_files(library.index_dir / "pqa_index_x") == ["week 1/reading/a.pdf"]
    assert bootstrap_module.build_settings().agent.index.index_directory == library.index_dir
    _write_files_zip(library.index_dir, "pqa_index_x", {"week 1/reading/a.pdf": "OK"})
    assert bootstrap_module.get_indexed_doc_count(library.index_dir / "pqa_index_x") == 1

    bootstrap_module.use_library(bootstrap_module.FIRST_LIBRARY)

    assert bootstrap_module.get_allowed_paths() == {"first.pdf"}
    assert bootstrap_module.get_unindexed_files(workspace_tmp_path / "index" / "none") == ["first.pdf"]


@pytest.mark.unit
def test_a_library_without_paper_list_reads_as_no_manifest(bootstrap_module, workspace_tmp_path):
    (workspace_tmp_path / "manifest.csv").write_text("file_location\nfirst.pdf\n", encoding="utf-8")
    bootstrap_module.use_library(_second_library(bootstrap_module, workspace_tmp_path))

    assert not bootstrap_module.manifest_exists()
    assert bootstrap_module.load_allowed_manifest_paths() == set()
    assert bootstrap_module.build_settings().agent.index.manifest_file is None


@pytest.mark.unit
def test_reload_library_takes_up_a_switch_saved_by_another_process(bootstrap_module, workspace_tmp_path):
    library = _second_library(bootstrap_module, workspace_tmp_path)

    assert bootstrap_module.reload_library() == library
    assert bootstrap_module.PAPER_DIR == library.paper_dir


@pytest.mark.unit
def test_from_env_gives_the_same_first_library_as_bootstrap(bootstrap_module):
    assert bootstrap_module.libraries.from_env() == bootstrap_module.FIRST_LIBRARY


@pytest.mark.unit
def test_importing_uses_the_library_the_command_line_named_without_changing_the_saved_one(
    bootstrap_module, workspace_tmp_path
):
    library = _second_library(bootstrap_module, workspace_tmp_path)
    bootstrap_module.libraries.switch("papers", bootstrap_module.FIRST_LIBRARY)
    sys.modules.pop("pdf_research_assistant.bootstrap", None)

    with mock.patch.dict(os.environ, {bootstrap_module.libraries.CHOSEN_ENV: "Module B"}):
        module = importlib.import_module("pdf_research_assistant.bootstrap")

    assert module.LIBRARY == library
    assert module.INDEX_DIR == workspace_tmp_path / "index" / "libraries" / "Module B"
    assert module.libraries.load(module.FIRST_LIBRARY)[1] == "papers"


# Paper list rows whose PDF is not in the folder (#187).


@pytest.mark.parametrize(
    "listed, in_scope, expected",
    [
        ({"b.pdf", "a.pdf", "here.pdf"}, {"here.pdf"}, ["a.pdf", "b.pdf"]),
        ({"here.pdf"}, {"here.pdf"}, []),
        # Without a paper list no row can be missing.
        (set(), {"here.pdf"}, []),
    ],
)
@pytest.mark.unit
def test_get_missing_listed_files_names_the_rows_in_scope_without_a_pdf(bootstrap_module, listed, in_scope, expected):
    with mock.patch.object(bootstrap_module, "get_allowed_paths", return_value=listed):
        assert bootstrap_module.get_missing_listed_files(in_scope) == expected


@pytest.mark.unit
def test_files_in_scope_already_listed_are_not_read_from_the_folder_again(bootstrap_module, workspace_tmp_path):
    index_dir = workspace_tmp_path / "index"
    index_dir.mkdir()
    write_files_zip(index_dir, {"old.pdf": "h1"})
    _write_texts(index_dir, {"old.pdf": "h1"})

    with mock.patch.object(bootstrap_module, "get_files_in_scope") as listing:
        unindexed = bootstrap_module.get_unindexed_files(index_dir, workspace_tmp_path, files_in_scope={"new.pdf"})
        out_of_scope = bootstrap_module.get_out_of_scope_files(
            index_dir, workspace_tmp_path, files_in_scope={"new.pdf"}
        )
        # Nothing in scope is an answer too, not a reason to read the folder.
        none_in_scope = bootstrap_module.get_unindexed_files(index_dir, workspace_tmp_path, files_in_scope=set())

    listing.assert_not_called()
    assert (unindexed, out_of_scope, none_in_scope) == (["new.pdf"], ["old.pdf"], [])
