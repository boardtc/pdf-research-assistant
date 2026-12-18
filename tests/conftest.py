import os
import shutil
import sys
import uuid
from pathlib import Path


# Use the price list that comes with LiteLLM instead of downloading it on import. The download added
# 30 seconds or more to every run and made the tests depend on the network. Set before anything imports
# LiteLLM; processes the tests start inherit it. Set it to False first to test against the latest list.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

# Keep a real .env out of the tests, with a fake key and no folders set, so a test that forgot to fake a model call
# can't spend money and none reads a real index (#186). python-dotenv loads nothing while PYTHON_DOTENV_DISABLED is
# set, LiteLLM's own loading included, and processes the tests start inherit all of this.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
for name in ("PAPER_DIR", "INDEX_DIR", "MANIFEST_PATH"):
    os.environ.pop(name, None)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"

# Keep a developer's own libraries.json out of the tests and the processes they start: with no file there is one
# library, the PAPER_DIR / MANIFEST_PATH / INDEX_DIR each test sets.
os.environ["PDF_RESEARCH_LIBRARIES_FILE"] = str(PROJECT_ROOT / "tests" / ".tmp" / "no-libraries.json")

for folder in (SRC_ROOT, PROJECT_ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import pytest

# The time limit on each test, fixtures included; see stuck_test_guard.py.
from stuck_test_guard import pytest_configure, pytest_runtest_protocol  # noqa: E402,F401


@pytest.fixture
def workspace_tmp_path():
    """A new empty folder under tests/.tmp/ for one test, removed afterwards."""
    root = PROJECT_ROOT / "tests" / ".tmp"
    root.mkdir(parents=True, exist_ok=True)
    path = root / str(uuid.uuid4())
    path.mkdir()
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def no_pytest_arguments():
    """Keep pytest's own command line away from the commands under test, which stop at arguments they don't know (#232).

    A test that needs arguments sets its own.
    """
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(sys, "argv", ["pytest"])
        yield


@pytest.fixture(scope="session", autouse=True)
def no_saved_local_llm_settings(tmp_path_factory):
    """Keep a developer's own local_llm.json out of the tests, which assume the hosted model by default."""
    from pdf_research_assistant import local_llm

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(local_llm, "CONFIG_PATH", tmp_path_factory.mktemp("local-llm") / "local_llm.json")
        yield


@pytest.fixture(scope="session", autouse=True)
def no_saved_sidebar_settings(tmp_path_factory):
    """Keep a developer's own saved_settings.json out of the tests, which assume the default settings."""
    from pdf_research_assistant import saved_settings

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(saved_settings, "SETTINGS_PATH", tmp_path_factory.mktemp("saved") / "saved_settings.json")
        yield

