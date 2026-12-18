"""Local LLM connection settings: saved by the app, read when PaperQA settings are built.

The answer model's settings live in local_llm.json in the project folder, which Git ignores. When that
file is missing or unusable, the app uses its hosted OpenAI model. It reads passages and writes answers,
so changing it leaves the index as it is.

The embedding model and the model that describes pictures can be local too. They are chosen with the same
details, kept with the other saved settings (settings_groups.py), and turned here into the model configs
PaperQA takes for them.
"""

import base64
import json
import math
import struct
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "local_llm.json"
CHECK_TIMEOUT_SECONDS = 5
# PaperQA's model client gives up on a request after 60 seconds unless told otherwise. A local model
# without a graphics card answers one request at a time, so requests waiting their turn need much longer.
REQUEST_TIMEOUT_SECONDS = 600
# PaperQA asks for all of a PDF's pictures to be described at once, so on a server that takes one request at a
# time the last of them waits for all the others. The time counts from when a request is sent, waiting included, so
# this stays long; PICTURE_REPLY_TOKENS is what keeps any one picture from taking up the server for most of it.
PICTURE_TIMEOUT_SECONDS = 3600
# The longest description a picture gets. Neither PaperQA nor its model client sets one, and a small model that starts
# repeating itself wrote over 11,000 tokens until the timeout stopped it (#259). Descriptions that served took under
# 500 tokens, and writing 1,024 takes about five minutes without a graphics card.
PICTURE_REPLY_TOKENS = 1024
# Passages sent in one request. PaperQA's model client sends 16, which took over three minutes without a graphics card.
EMBEDDING_BATCH_SIZE = 4
# How long the connection check waits for a model to load and answer.
PROBE_TIMEOUT_SECONDS = 120

# Ollama gives a model 4,096 tokens of context unless told otherwise and cuts a longer prompt short without saying so.
# These are tokens to leave room for, on the generous side. Dense text, such as a table, makes a token of about
# three characters, where ordinary English makes one of four or more.
DENSE_CHARACTERS_PER_TOKEN = 3
CONTEXT_STEP = 4096
# PaperQA's instructions, the question and the reply, with some thinking. The answer itself is written from summaries
# that together are shorter than this and the smallest context.
PROMPT_AND_REPLY_TOKENS = 4096
PICTURE_CONTEXT_TOKENS = 4096
SMALLEST_ANSWER_CONTEXT = 8192
# A picture is described with the text of its own page and the one on each side (parsing.enrichment_page_radius).
PICTURE_TEXT_CHARACTERS = 3 * 6000
# OpenAI-compatible servers ignore the key, but the client library refuses to send a request without one.
PLACEHOLDER_API_KEY = "not-needed"

OLLAMA = "ollama"
OPENAI_COMPATIBLE = "openai_compatible"
PROVIDERS = {
    OLLAMA: {
        "label": "Ollama",
        "default_address": "http://localhost:11434",
        "models_path": "/api/tags",
        "models_key": "models",
        "name_key": "name",
        "litellm_prefix": "ollama/",
    },
    OPENAI_COMPATIBLE: {
        "label": "OpenAI-compatible server",
        "default_address": "http://localhost:1234/v1",
        "models_path": "/models",
        "models_key": "data",
        "name_key": "id",
        "litellm_prefix": "openai/",
    },
}
FIELDS = ("provider", "address", "model")
# Kept only when it is on, so settings and presets saved before it existed stay the same.
THINKING_OFF = "turn_off_thinking"


class LocalServerError(Exception):
    """The local model server could not be reached or did not answer as expected."""


def clean_config(provider: str, address: str, model: str, turn_off_thinking: bool = False) -> dict:
    """Return the settings as typed, without stray spaces or a trailing slash on the address."""
    config = {"provider": provider.strip(), "address": address.strip().rstrip("/"), "model": model.strip()}
    return config | {THINKING_OFF: True} if turn_off_thinking else config


def keep_known_fields(config: dict) -> dict:
    """Return usable settings with only the fields the app knows."""
    kept = {field: config[field] for field in FIELDS}
    return kept | {THINKING_OFF: True} if config.get(THINKING_OFF) is True else kept


def find_field_problems(config: object) -> list[str]:
    """Return a plain-language problem for each setting that cannot work, or an empty list."""
    if not isinstance(config, dict):
        return ["The saved local LLM settings are not in the expected format."]
    problems = []
    if config.get("provider") not in PROVIDERS:
        problems.append("Choose a local server type from the list.")
    address = urlparse(str(config.get("address") or ""))
    if address.scheme not in ("http", "https") or not address.netloc:
        problems.append(
            "The server address must start with http:// or https://, for example http://localhost:11434."
        )
    if not str(config.get("model") or "").strip():
        problems.append("Enter the name of the model to use.")
    return problems


def load_config(path: Path | None = None) -> dict | None:
    """Return the saved local LLM settings, or None when there are none that can be used."""
    config_path = path or CONFIG_PATH
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if find_field_problems(config):
        return None
    return keep_known_fields(config)


def save_config(config: dict, path: Path | None = None) -> None:
    (path or CONFIG_PATH).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def clear_config(path: Path | None = None) -> bool:
    """Remove the saved settings so the app uses its hosted model; return whether any were saved."""
    config_path = path or CONFIG_PATH
    if not config_path.exists():
        return False
    config_path.unlink()
    return True


def list_models(config: dict) -> list[str]:
    """Ask the local server which models it has."""
    provider = PROVIDERS[config["provider"]]
    url = config["address"] + provider["models_path"]
    try:
        with urllib.request.urlopen(url, timeout=CHECK_TIMEOUT_SECONDS) as response:
            body = response.read()
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or exc
        raise LocalServerError(str(reason)) from exc
    try:
        return [str(item[provider["name_key"]]) for item in json.loads(body)[provider["models_key"]]]
    except (ValueError, KeyError, TypeError) as exc:
        raise LocalServerError(f"{url} did not answer like a model server.") from exc


def model_is_listed(model: str, names: list[str]) -> bool:
    """Return whether the server has the model; Ollama lists "name:latest" for a model typed as "name"."""
    return model in names or f"{model}:latest" in names


def check_connection(config: dict) -> tuple[bool, str]:
    """Check the settings against the running server and say, in plain language, whether they are ready."""
    problems = find_field_problems(config)
    if problems:
        return False, " ".join(problems)
    label = PROVIDERS[config["provider"]]["label"]
    try:
        names = list_models(config)
    except LocalServerError as exc:
        return False, (
            f"Could not reach {label} at {config['address']}. "
            f"Check that it is running and that the address is right. Details: {exc}"
        )
    if not model_is_listed(config["model"], names):
        available = f"Available models: {', '.join(names)}." if names else "No models are installed there yet."
        return False, f'Connected to {label}, but the model "{config["model"]}" is not available there. {available}'
    return True, f'Ready: {label} at {config["address"]} has the model "{config["model"]}".'


def ask_server(url: str, body: dict) -> dict:
    """Send the local server a request and return its reply; raise LocalServerError with its own words if it fails."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {PLACEHOLDER_API_KEY}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT_SECONDS) as response:
            reply = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise LocalServerError(exc.read().decode("utf-8", errors="replace").strip() or str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise LocalServerError(str(getattr(exc, "reason", None) or exc)) from exc
    if not isinstance(reply, dict):
        raise LocalServerError(f"{url} did not answer like a model server.")
    return reply


def ask_for_embedding(config: dict, text: str) -> None:
    """Ask the local server to embed a text; raise LocalServerError unless it returns an embedding."""
    if config["provider"] == OLLAMA:
        reply = ask_server(
            config["address"] + "/api/embed",
            {
                "model": config["model"],
                "input": [text],
                # Say so when the text is too long for the model, instead of cutting it short.
                "truncate": False,
                "options": {"num_ctx": embedding_context(len(text))},
            },
        )
        embeddings = reply.get("embeddings")
    else:
        reply = ask_server(config["address"] + "/embeddings", {"model": config["model"], "input": [text]})
        embeddings = [item.get("embedding") for item in reply.get("data") or [] if isinstance(item, dict)]
    if not embeddings or not embeddings[0]:
        raise LocalServerError("The reply holds no embeddings.")


def check_embedding(config: dict, chunk_chars: int) -> tuple[bool, str]:
    """Check that the server has the embedding model and that it embeds a passage of this many characters."""
    ready, message = check_connection(config)
    if not ready:
        return ready, message
    label = PROVIDERS[config["provider"]]["label"]
    try:
        ask_for_embedding(config, "passage")
    except LocalServerError as exc:
        return False, (
            f'Connected to {label}, but the model "{config["model"]}" did not return embeddings. '
            f"Choose a model made for embeddings. Details: {exc}"
        )
    sentence = "The students who took part said that the feedback helped them to improve their work. "
    try:
        ask_for_embedding(config, (sentence * (chunk_chars // len(sentence) + 1))[:chunk_chars])
    except LocalServerError as exc:
        return False, (
            f'The model "{config["model"]}" returns embeddings, but could not embed a whole passage of '
            f"{chunk_chars:,} characters. Choose a model that reads longer texts, or lower **Chunk size** under "
            f"**Library and index settings**. Details: {exc}"
        )
    return True, f"{message[:-1]}, and it returned embeddings for a whole passage."


def small_picture() -> str:
    """Return a plain grey 64 by 64 PNG as a data URL. Some models turn down anything much smaller."""

    def part(name: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    rows = (b"\x00" + b"\x80" * 64) * 64
    png = (
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 0, 0, 0, 0))
        + part(b"IDAT", zlib.compress(rows))
        + part(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def ask_about_picture(config: dict) -> None:
    """Raise LocalServerError unless the model reads pictures: Ollama says so, and other servers are sent one."""
    if config["provider"] == OLLAMA:
        reply = ask_server(config["address"] + "/api/show", {"model": config["model"]})
        if "vision" not in (reply.get("capabilities") or []):
            raise LocalServerError("Ollama lists no vision capability for it.")
        return
    content = [
        {"type": "text", "text": "What colour is this picture?"},
        {"type": "image_url", "image_url": {"url": small_picture()}},
    ]
    reply = ask_server(
        config["address"] + "/chat/completions",
        {"model": config["model"], "messages": [{"role": "user", "content": content}], "max_tokens": 16},
    )
    if not reply.get("choices"):
        raise LocalServerError("The reply holds no answer.")


def check_pictures(config: dict) -> tuple[bool, str]:
    """Check that the server has the model and that it reads pictures."""
    ready, message = check_connection(config)
    if not ready:
        return ready, message
    try:
        ask_about_picture(config)
    except LocalServerError as exc:
        label = PROVIDERS[config["provider"]]["label"]
        return False, (
            f'Connected to {label}, but the model "{config["model"]}" cannot read pictures. '
            f"Choose a model that reads images as well as text. Details: {exc}"
        )
    return True, f"{message[:-1]}, and it can read pictures."


def litellm_model(config: dict) -> tuple[str, dict]:
    """Return the model name and model config PaperQA needs to send requests to the local server."""
    name = PROVIDERS[config["provider"]]["litellm_prefix"] + config["model"]
    params = {"model": name, "api_base": config["address"]}
    if config["provider"] == OPENAI_COMPATIBLE:
        params["api_key"] = PLACEHOLDER_API_KEY
    if config.get(THINKING_OFF):
        if config["provider"] == OLLAMA:
            params["think"] = False
        else:
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return name, {
        "model_list": [{"model_name": name, "litellm_params": params}],
        "router_kwargs": {"timeout": REQUEST_TIMEOUT_SECONDS},
    }


def litellm_embedding(config: dict) -> tuple[str, dict]:
    """Return the `embedding` and `embedding_config` PaperQA needs to embed passages on the local server."""
    name, model_config = litellm_model(config)
    return name, model_config | {
        "kwargs": {"timeout": REQUEST_TIMEOUT_SECONDS, "num_retries": 3},
        "batch_size": EMBEDDING_BATCH_SIZE,
    }


def litellm_picture_model(config: dict) -> tuple[str, dict]:
    """Return the `enrichment_llm` and `enrichment_llm_config` PaperQA needs to describe pictures locally."""
    name, model_config = litellm_model(config)
    # PaperQA asks for a description without a length, so the limit goes with every request to this server.
    model_config["model_list"][0]["litellm_params"]["max_tokens"] = PICTURE_REPLY_TOKENS
    return name, model_config | {"router_kwargs": {"timeout": PICTURE_TIMEOUT_SECONDS}}


def request_settings(model_config: dict | None) -> dict:
    """Return what a PaperQA model config sends with each request, or an empty dict when it names no server."""
    models = (model_config or {}).get("model_list") or [{}]
    return models[0].get("litellm_params") or {}


def server_address(model_config: dict | None) -> str | None:
    """Return the address of the server a PaperQA model config uses, or None when it leaves that to LiteLLM."""
    return request_settings(model_config).get("api_base")


def is_local(model_config: dict | None) -> bool:
    return server_address(model_config) is not None


def read_config(name: str, model_config: dict | None) -> dict | None:
    """Return the local settings a model name and config were made from, or None for a hosted model."""
    address = server_address(model_config)
    if address is None:
        return None
    prefix, _slash, model = name.partition("/")
    provider = next(key for key, value in PROVIDERS.items() if value["litellm_prefix"] == f"{prefix}/")
    params = request_settings(model_config)
    return clean_config(provider, address, model, "think" in params or "extra_body" in params)


def context_for(tokens: float) -> int:
    """Return a context length that holds this many tokens, in steps so small changes don't reload the model."""
    return math.ceil(tokens / CONTEXT_STEP) * CONTEXT_STEP


def embedding_context(characters: int) -> int:
    return context_for(characters / DENSE_CHARACTERS_PER_TOKEN)


def fit_context(settings: object) -> None:
    """Give each model Ollama runs a context long enough for the passages these PaperQA settings send it.

    Call this once the chunk size and the images and tables choice are on the settings. Other servers fix the context
    when they load the model, so nothing is sent to them.
    """
    chunk_chars = settings.parsing.reader_config["chunk_chars"]
    answer = chunk_chars / DENSE_CHARACTERS_PER_TOKEN + PROMPT_AND_REPLY_TOKENS
    if settings.parsing.multimodal:
        answer += PICTURE_CONTEXT_TOKENS
    answer_context = max(context_for(answer), SMALLEST_ANSWER_CONTEXT)
    picture_context = context_for(
        PICTURE_TEXT_CHARACTERS / DENSE_CHARACTERS_PER_TOKEN + PROMPT_AND_REPLY_TOKENS + PICTURE_CONTEXT_TOKENS
    )
    for model_config, context in (
        (settings.llm_config, answer_context),
        (settings.summary_llm_config, answer_context),
        (settings.agent.agent_llm_config, answer_context),
        (settings.embedding_config, embedding_context(chunk_chars)),
        (settings.parsing.enrichment_llm_config, picture_context),
    ):
        params = request_settings(model_config)
        if params.get("model", "").startswith(PROVIDERS[OLLAMA]["litellm_prefix"]):
            params["num_ctx"] = context


def describe_model(config: dict) -> str:
    """Return a local model and its server in a few words."""
    return f"{config['model']} ({PROVIDERS[config['provider']]['label']} at {config['address']})"


def describe_answer_model(config: dict | None, hosted_model: str) -> str:
    """Say in one line which model currently writes the answers."""
    if config is None:
        return f"Answers come from OpenAI ({hosted_model})."
    return f"Answers come from the local model {describe_model(config)}."
