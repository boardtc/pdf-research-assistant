"""Integration test: with every model local and no OpenAI key, a rebuild and a question send nothing to OpenAI (#242).

PaperQA, LiteLLM and the app run for real, in this process. A small stand-in model server on this computer answers in
place of Ollama and an OpenAI-compatible server, and every other address the process looks up is written down and
refused. The last test puts one OpenAI model back, to show that a request to OpenAI would have been seen.
"""

import asyncio
import importlib
import json
import pickle
import re
import shutil
import socket
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from test_integration_tiny_pdf import (
    FIXTURE_PDF,
    PDF_NAME,
    QUESTION,
    QUOTE,
    REBUILD_ATTEMPTS,
    forget_project_modules,
    rebuild_once,
)

pytestmark = pytest.mark.integration

THIS_COMPUTER = {"127.0.0.1", "localhost", "::1", "", None}
# LiteLLM's public list of model prices. Asking for it sends none of the user's text.
PRICE_LIST_HOST = "raw.githubusercontent.com"
CITATION = "Tests, A. (2026). Tiny enthusiasm. Journal of Tests."
PICTURE_DESCRIPTION = "A plain orange square."
# What the model asks PaperQA's tools to do, in the order it asks.
TOOL_ARGUMENTS = {
    "paper_search": {"query": "teacher enthusiasm", "min_year": None, "max_year": None},
    "gather_evidence": {"question": QUESTION},
    "gen_answer": {},
    "complete": {"has_successful_answer": True},
}


class ModelServer:
    """Answer as Ollama and as an OpenAI-compatible server, and keep every request."""

    def __init__(self):
        self.requests = []
        self.steps = iter(TOOL_ARGUMENTS.items())
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append((self.path, body))
                reply = json.dumps(owner.reply(self.path, body)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def sent_to(self, path: str) -> list[dict]:
        return [body for asked, body in self.requests if asked == path]

    def reply(self, path: str, body: dict) -> dict:
        if path == "/api/show":
            return {"capabilities": ["embedding", "vision"], "model_info": {}}
        if path == "/api/embed":
            return {"embeddings": [[1.0, 0.5, 0.25]] * len(body["input"]), "prompt_eval_count": 1}
        if path == "/api/generate":
            return {"response": PICTURE_DESCRIPTION, "done": True, "prompt_eval_count": 1, "eval_count": 1}
        assert path == "/v1/chat/completions", path
        return {
            "id": "reply",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": self.message(body)}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def message(self, body: dict) -> dict:
        asked = json.dumps(body["messages"])
        if body.get("tools"):
            name, arguments = next(self.steps)
            call = {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            return {"role": "assistant", "content": None, "tool_calls": [call]}
        if "relevance_score" in asked:
            text = json.dumps({"summary": QUOTE, "relevance_score": 9})
        elif "citation" in asked.lower() and "pqac-" not in asked:
            text = CITATION
        else:
            cited = re.search(r"pqac-\w{8}", asked)
            text = f"Yes, it helps ({cited.group() if cited else 'no passage'})."
        return {"role": "assistant", "content": text}


@pytest.fixture
def addresses_looked_up(monkeypatch):
    """Refuse to look up any other computer's address, and return the names asked for."""
    names = []
    look_up = socket.getaddrinfo

    def only_this_computer(host, *args, **kwargs):
        host = host.decode() if isinstance(host, bytes) else host
        if host in THIS_COMPUTER:
            return look_up(host, *args, **kwargs)
        names.append(host)
        raise socket.gaierror(f"{host} is not this computer")

    monkeypatch.setattr(socket, "getaddrinfo", only_this_computer)
    return names


def make_pdf_with_a_picture(path) -> None:
    """Write the tiny fixture PDF with a small picture on its page."""
    from PIL import Image
    from pypdf import PdfReader, PdfWriter, Transformation

    picture = path.with_name("picture.pdf.tmp")
    Image.new("RGB", (120, 120), "orange").save(picture, format="PDF")
    writer = PdfWriter(clone_from=FIXTURE_PDF)
    writer.pages[0].merge_transformed_page(PdfReader(picture).pages[0], Transformation().translate(40, 60))
    writer.write(path)
    picture.unlink()


@pytest.fixture
def local_app(tmp_path, monkeypatch, addresses_looked_up):
    """Load the app with a local model for every job, pictures included, and no OpenAI key."""
    from pdf_research_assistant import local_llm, saved_settings

    papers = tmp_path / "papers"
    papers.mkdir()
    make_pdf_with_a_picture(papers / PDF_NAME)
    monkeypatch.setenv("PAPER_DIR", str(papers))
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    # No paper list, so the answer model is asked for the citation too.
    monkeypatch.setenv("MANIFEST_PATH", str(tmp_path / "manifest.csv"))
    monkeypatch.setenv("PQA_INDEX_DONT_CACHE_INDEXES", "true")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(local_llm, "CONFIG_PATH", tmp_path / "local_llm.json")
    monkeypatch.setattr(saved_settings, "SETTINGS_PATH", tmp_path / "saved_settings.json")

    server = ModelServer()
    local_llm.save_config(local_llm.clean_config("openai_compatible", f"{server.address}/v1", "answers"))
    saved_settings.save_value("embedding", local_llm.clean_config("ollama", server.address, "embeddings"))
    saved_settings.save_value("enrichment_llm", local_llm.clean_config("ollama", server.address, "pictures", True))
    saved_settings.save_value("multimodal", "on_with_enrichment")
    forget_project_modules()
    try:
        rebuild = importlib.import_module("pdf_research_assistant.rebuild")
        yield SimpleNamespace(
            server=server, rebuild=rebuild, looked_up=addresses_looked_up, saved_settings=saved_settings
        )
    finally:
        server.close()
        forget_project_modules()
        shutil.rmtree(tmp_path / "index", ignore_errors=True)


def run_rebuild(rebuild) -> str:
    # On Windows another program can briefly lock a new index file; a user would run the rebuild again.
    for _attempt in range(REBUILD_ATTEMPTS):
        output = asyncio.run(rebuild_once(rebuild))
        if "Indexed after run: 1" in output:
            break
    return output


def test_a_rebuild_and_a_question_with_local_models_send_nothing_to_openai(local_app, monkeypatch):
    from pdf_research_assistant import local_llm, openai_use, query_once

    settings = local_app.rebuild.settings
    assert openai_use.describe(settings) == "**Sent to OpenAI:** nothing, with the settings in use."
    assert openai_use.describe_rebuild(settings) == "Sent to OpenAI: nothing"

    output = run_rebuild(local_app.rebuild)

    assert "Indexed after run: 1" in output, output
    index_dir = local_app.rebuild.get_active_index_dir()
    files = pickle.loads(zlib.decompress((index_dir / "files.zip").read_bytes()))
    saved = pickle.loads(zlib.decompress((index_dir / "docs" / f"{files[PDF_NAME]}.zip").read_bytes()))
    assert next(iter(saved.docs.values())).citation.startswith("Tests, A. (2026)")
    descriptions = [media.info.get("enriched_description") for text in saved.texts for media in text.media]
    assert descriptions and all(PICTURE_DESCRIPTION in described for described in descriptions)
    embedded, pictures = local_app.server.sent_to("/api/embed"), local_app.server.sent_to("/api/generate")
    assert any("genuine enthusiasm" in " ".join(body["input"]) for body in embedded)
    assert all(body["options"]["num_ctx"] >= 4096 for body in embedded + pictures)
    assert all(body["images"] and body["think"] is False for body in pictures)
    assert all(body["options"]["num_predict"] == local_llm.PICTURE_REPLY_TOKENS for body in pictures)

    monkeypatch.setattr(query_once, "build_settings", importlib.import_module(
        "pdf_research_assistant.bootstrap").build_settings)
    payload = query_once.run_query_payload(QUESTION)

    assert payload["ok"] is True, payload
    assert "Yes, it helps (Tests2026" in payload["answer"]
    assert [context["context"] for context in payload["contexts"]] == [QUOTE]
    assert payload["cost"] == 0
    assert len(local_app.server.sent_to("/api/embed")) > len(embedded)

    assert set(local_app.looked_up) <= {PRICE_LIST_HOST}


def test_a_request_to_openai_would_have_been_seen(local_app):
    local_app.saved_settings.forget(["embedding"])
    local_app.rebuild.settings = importlib.import_module("pdf_research_assistant.bootstrap").build_settings()
    model = local_app.rebuild.settings.get_embedding_model()

    with pytest.MonkeyPatch.context() as env:
        env.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
        with pytest.raises(Exception, match="(?i)connection"):
            asyncio.run(model.embed_documents(["text"]))

    assert "api.openai.com" in local_app.looked_up


def test_a_picture_sent_to_an_openai_compatible_server_has_its_reply_capped():
    from aviary.core import Message
    from paperqa import Settings

    from pdf_research_assistant import local_llm

    server = ModelServer()
    try:
        name, config = local_llm.litellm_picture_model(
            local_llm.clean_config("openai_compatible", f"{server.address}/v1", "pictures")
        )
        model = Settings(parsing={"enrichment_llm": name, "enrichment_llm_config": config}).get_enrichment_llm()

        asyncio.run(model.call_single(messages=[Message(content="Describe the picture.")]))
    finally:
        server.close()

    assert [body["max_tokens"] for body in server.sent_to("/v1/chat/completions")] == [local_llm.PICTURE_REPLY_TOKENS]
