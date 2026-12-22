"""The package's own start-up: what every process the app starts sets before LiteLLM is imported."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import pdf_research_assistant

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = PROJECT_ROOT / "src" / "pdf_research_assistant"


@pytest.mark.unit
def test_use_local_price_list_has_litellm_use_its_own_copy_of_its_price_list_when_nothing_says_otherwise():
    environ = {}

    pdf_research_assistant.use_local_price_list(environ)

    assert environ == {pdf_research_assistant.LOCAL_PRICE_LIST_ENV: "True"}


@pytest.mark.unit
@pytest.mark.parametrize("choice", ["False", "True"])
def test_use_local_price_list_keeps_a_choice_already_made(choice):
    environ = {pdf_research_assistant.LOCAL_PRICE_LIST_ENV: choice}

    pdf_research_assistant.use_local_price_list(environ)

    assert environ == {pdf_research_assistant.LOCAL_PRICE_LIST_ENV: choice}


@pytest.mark.unit
def test_the_variable_is_the_one_litellm_reads():
    assert pdf_research_assistant.LOCAL_PRICE_LIST_ENV == "LITELLM_LOCAL_MODEL_COST_MAP"


# Run in a fresh process: loads an entry point the way the app starts it, then makes the embedding model PaperQA
# makes for each question, and counts what LiteLLM fetched from the internet, which it never gets here as the fetch is
# faked. A script the app runs by path has its own folder first on sys.path, as `python <script>` gives it.
PRICE_LIST_PROBE = """
import ast
import json
import os
import runpy
import sys

import httpx

fetches = []
def no_fetch(url, *args, **kwargs):
    fetches.append(str(url))
    raise httpx.ConnectError("no network in the tests")
httpx.get = no_fetch

how, target = sys.argv[1], sys.argv[2]
if how == "module":
    __import__(target)
else:
    sys.path.insert(0, os.path.dirname(target))
    if how == "script":
        runpy.run_path(target, run_name="probe")
    else:
        # The Streamlit page draws itself as it runs, so only its imports run, in its own order.
        with open(target, encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        exec(compile(ast.Module(body=imports, type_ignores=[]), target, "exec"), {"__name__": "probe"})

from lmi.embeddings import LiteLLMEmbeddingModel

model = LiteLLMEmbeddingModel(name="text-embedding-3-small")
print(json.dumps({"fetched": fetches, "env": os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP"), "ndim": model.ndim}))
"""


def run_price_list_probe(tmp_path, how: str, target: str, **extra_env) -> dict:
    env = {key: value for key, value in os.environ.items() if key != "LITELLM_LOCAL_MODEL_COST_MAP"}
    env |= {
        "PAPER_DIR": str(tmp_path / "papers"),
        "INDEX_DIR": str(tmp_path / "index"),
        "PDF_RESEARCH_LIBRARIES_FILE": str(tmp_path / "libraries.json"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONPATH": str(PROJECT_ROOT / "src"),
        **extra_env,
    }
    completed = subprocess.run(
        [sys.executable, "-c", PRICE_LIST_PROBE, how, target],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("how", "target"),
    [
        # The query process, by path, as query_client.py and the CLI start it.
        ("script", str(PACKAGE_DIR / "query_once.py")),
        # The exhaustive search process, by path, as exhaustive_client.py starts it.
        ("script", str(PACKAGE_DIR / "exhaustive.py")),
        # The Streamlit page, by path, as `streamlit run` runs it.
        ("imports", str(PACKAGE_DIR / "app.py")),
        # The `pdf-research` command's entry point.
        ("module", "pdf_research_assistant.cli"),
        # The rebuild process (#260).
        ("script", str(PACKAGE_DIR / "rebuild.py")),
    ],
    ids=["query process", "exhaustive process", "streamlit page", "cli", "rebuild process"],
)
def test_no_process_the_app_starts_fetches_litellms_price_list(tmp_path, how, target):
    """Importing LiteLLM fetched its price list from the internet, and so did each embedding model PaperQA makes for a
    question. On a network where the fetch first waits on IPv6 addresses that never answer, each fetch took about 20
    seconds: a query process took 43 seconds to answer a question from a stand-in for OpenAI, against 4 to 6 (#263)."""
    result = run_price_list_probe(tmp_path, how, target)

    assert result == {"fetched": [], "env": "True", "ndim": 1536}


@pytest.mark.integration
def test_a_process_the_app_starts_keeps_a_price_list_choice_already_made(tmp_path):
    result = run_price_list_probe(
        tmp_path, "script", str(PACKAGE_DIR / "query_once.py"), LITELLM_LOCAL_MODEL_COST_MAP="False"
    )

    # LiteLLM fetches the latest list, which fails here as there is no network in the tests, and then uses its own.
    assert result["env"] == "False"
    assert result["fetched"]
    assert result["ndim"] == 1536
