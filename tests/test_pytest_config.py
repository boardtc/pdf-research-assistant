import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import dotenv
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _collect(root):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return result.stdout + result.stderr


@pytest.mark.integration
def test_a_bare_pytest_run_collects_only_the_projects_own_tests(tmp_path):
    # The pre-push hook runs a bare `python -m pytest` from the project root. Copies of the
    # project in folders such as .claude/worktrees must not be collected with it.
    shutil.copy(PROJECT_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_own.py").write_text("def test_own():\n    pass\n")
    stray = tmp_path / ".claude" / "worktrees" / "copy" / "tests"
    stray.mkdir(parents=True)
    (stray / "test_stray.py").write_text("def test_stray():\n    pass\n")

    output = _collect(tmp_path)

    assert "test_own.py::test_own" in output
    assert "test_stray" not in output


@pytest.mark.unit
def test_every_test_has_one_type(request):
    """unit or integration, so that each type can be run on its own (pyproject.toml says what each is).

    It sees only the tests collected in this run, so it does its job on a full run, as the pre-push hook and CI do.
    """
    # Read from pyproject.toml itself: pytest's own list also holds the marks it and its plugins add, such as parametrize.
    settings = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    types = {line.split(":")[0] for line in settings["tool"]["pytest"]["ini_options"]["markers"]}
    assert "unit" in types, types
    wrong = {
        item.nodeid.split("[")[0]
        for item in request.session.items
        if len(types & {marker.name for marker in item.iter_markers()}) != 1
    }
    marks = ", @pytest.mark.".join(sorted(types))
    assert not wrong, f"give each of these exactly one of @pytest.mark.{marks}:\n" + "\n".join(sorted(wrong))


@pytest.mark.unit
def test_every_module_has_a_test_file_of_the_same_name():
    modules = sorted(path.stem for path in (PROJECT_ROOT / "src" / "pdf_research_assistant").glob("*.py"))
    assert len(modules) > 20, modules
    missing = [name for name in modules if name != "__init__" and not (PROJECT_ROOT / "tests" / f"test_{name}.py").exists()]
    assert not missing, "add tests/test_<module>.py for: " + ", ".join(missing)


@pytest.mark.unit
def test_the_tests_use_litellms_own_copy_of_its_price_list():
    # Without this, importing LiteLLM downloads its price list first, which added 30 seconds or more to
    # every test run, and made the run depend on the network.
    assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") == "True"


@pytest.mark.unit
def test_the_tests_never_have_a_real_key_or_real_folders():
    # Compared first, so a failure never prints a real key.
    is_fake = os.environ.get("OPENAI_API_KEY") == "sk-test-not-a-real-key"
    folders_set = [name for name in ("PAPER_DIR", "INDEX_DIR", "MANIFEST_PATH") if name in os.environ]
    assert is_fake
    assert folders_set == []


@pytest.mark.unit
def test_no_test_sees_pytests_own_command_line():
    # The commands stop at arguments they don't know, so `python -m pytest -q` failed every test that called a
    # command's main() without setting a command line first (#232).
    assert sys.argv == ["pytest"]


@pytest.mark.integration
def test_no_env_file_is_loaded_in_the_tests_or_the_processes_they_start(tmp_path):
    (tmp_path / ".env").write_text("FROM_ENV_FILE=yes\n", encoding="utf-8")
    code = "import os, dotenv; dotenv.load_dotenv('.env'); print(os.getenv('FROM_ENV_FILE'))"

    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert result.stdout.strip() == "None"
    assert dotenv.load_dotenv(tmp_path / ".env") is False
    assert "FROM_ENV_FILE" not in os.environ
