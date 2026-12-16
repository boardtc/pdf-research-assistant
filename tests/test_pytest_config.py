import os
import shutil
import subprocess
import sys
from pathlib import Path

import dotenv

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


def test_the_tests_use_litellms_own_copy_of_its_price_list():
    # Without this, importing LiteLLM downloads its price list first, which added 30 seconds or more to
    # every test run, and made the run depend on the network.
    assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") == "True"


def test_the_tests_never_have_a_real_key_or_real_folders():
    # Compared first, so a failure never prints a real key.
    is_fake = os.environ.get("OPENAI_API_KEY") == "sk-test-not-a-real-key"
    folders_set = [name for name in ("PAPER_DIR", "INDEX_DIR", "MANIFEST_PATH") if name in os.environ]
    assert is_fake
    assert folders_set == []


def test_no_test_sees_pytests_own_command_line():
    # The commands stop at arguments they don't know, so `python -m pytest -q` failed every test that called a
    # command's main() without setting a command line first (#232).
    assert sys.argv == ["pytest"]


def test_no_env_file_is_loaded_in_the_tests_or_the_processes_they_start(tmp_path):
    (tmp_path / ".env").write_text("FROM_ENV_FILE=yes\n", encoding="utf-8")
    code = "import os, dotenv; dotenv.load_dotenv('.env'); print(os.getenv('FROM_ENV_FILE'))"

    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert result.stdout.strip() == "None"
    assert dotenv.load_dotenv(tmp_path / ".env") is False
    assert "FROM_ENV_FILE" not in os.environ
