import io
import json
import urllib.error
from unittest import mock

import pytest

from pdf_research_assistant import local_llm

OLLAMA_CONFIG = {"provider": "ollama", "address": "http://localhost:11434", "model": "llama3.2"}
COMPATIBLE_CONFIG = {"provider": "openai_compatible", "address": "http://localhost:1234/v1", "model": "qwen2.5"}


def fake_server(payload):
    """Stand in for urlopen, answering every request with `payload` as JSON."""
    return mock.patch.object(
        local_llm.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode("utf-8"))
    )


@pytest.mark.unit
def test_clean_config_trims_spaces_and_the_trailing_slash():
    assert local_llm.clean_config(" ollama ", " http://localhost:11434/ ", " llama3.2 ") == OLLAMA_CONFIG


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (OLLAMA_CONFIG, []),
        (COMPATIBLE_CONFIG, []),
        (OLLAMA_CONFIG | {"provider": "other"}, ["Choose a local server type from the list."]),
        (
            OLLAMA_CONFIG | {"address": "localhost:11434"},
            ["The server address must start with http:// or https://, for example http://localhost:11434."],
        ),
        (
            OLLAMA_CONFIG | {"address": "http://"},
            ["The server address must start with http:// or https://, for example http://localhost:11434."],
        ),
        (OLLAMA_CONFIG | {"model": ""}, ["Enter the name of the model to use."]),
        ({"provider": "ollama"}, 2),
        ("not a dict", ["The saved local LLM settings are not in the expected format."]),
    ],
    ids=["ollama", "compatible", "bad-provider", "no-scheme", "no-host", "no-model", "missing-fields", "not-a-dict"],
)
@pytest.mark.unit
def test_find_field_problems_explains_each_bad_field(config, expected):
    problems = local_llm.find_field_problems(config)

    if isinstance(expected, int):
        assert len(problems) == expected
    else:
        assert problems == expected


@pytest.mark.unit
def test_save_then_load_returns_the_same_config(tmp_path):
    path = tmp_path / "local_llm.json"

    local_llm.save_config(OLLAMA_CONFIG, path)

    assert local_llm.load_config(path) == OLLAMA_CONFIG


@pytest.mark.unit
def test_load_config_is_none_when_nothing_is_saved(tmp_path):
    assert local_llm.load_config(tmp_path / "local_llm.json") is None


@pytest.mark.parametrize("content", ["{not json", json.dumps({"provider": "ollama"}), json.dumps(["a list"])])
@pytest.mark.unit
def test_load_config_is_none_when_the_saved_file_cannot_be_used(tmp_path, content):
    path = tmp_path / "local_llm.json"
    path.write_text(content, encoding="utf-8")

    assert local_llm.load_config(path) is None


@pytest.mark.unit
def test_load_config_uses_the_default_path_when_none_is_given(tmp_path):
    path = tmp_path / "local_llm.json"
    with mock.patch.object(local_llm, "CONFIG_PATH", path):
        local_llm.save_config(COMPATIBLE_CONFIG)

        assert local_llm.load_config() == COMPATIBLE_CONFIG
        assert local_llm.clear_config() is True
    assert not path.exists()


@pytest.mark.unit
def test_clear_config_reports_when_there_was_nothing_to_remove(tmp_path):
    assert local_llm.clear_config(tmp_path / "local_llm.json") is False


@pytest.mark.unit
def test_list_models_reads_ollama_model_names():
    with fake_server({"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5:7b"}]}) as urlopen:
        names = local_llm.list_models(OLLAMA_CONFIG)

    assert names == ["llama3.2:latest", "qwen2.5:7b"]
    assert urlopen.call_args.args[0] == "http://localhost:11434/api/tags"
    assert urlopen.call_args.kwargs == {"timeout": local_llm.CHECK_TIMEOUT_SECONDS}


@pytest.mark.unit
def test_list_models_reads_openai_compatible_model_ids():
    with fake_server({"data": [{"id": "qwen2.5"}, {"id": "phi-4"}]}) as urlopen:
        names = local_llm.list_models(COMPATIBLE_CONFIG)

    assert names == ["qwen2.5", "phi-4"]
    assert urlopen.call_args.args[0] == "http://localhost:1234/v1/models"


@pytest.mark.unit
def test_list_models_says_when_the_server_cannot_be_reached():
    failure = urllib.error.URLError("connection refused")
    with mock.patch.object(local_llm.urllib.request, "urlopen", side_effect=failure):
        with pytest.raises(local_llm.LocalServerError, match="connection refused"):
            local_llm.list_models(OLLAMA_CONFIG)


@pytest.mark.parametrize("payload", ["plain text", {"unexpected": []}, {"models": [{"no_name": 1}]}])
@pytest.mark.unit
def test_list_models_says_when_the_reply_is_not_a_model_list(payload):
    with fake_server(payload):
        with pytest.raises(local_llm.LocalServerError, match="did not answer like"):
            local_llm.list_models(OLLAMA_CONFIG)


@pytest.mark.unit
def test_list_models_says_when_the_reply_is_not_json():
    with mock.patch.object(local_llm.urllib.request, "urlopen", return_value=io.BytesIO(b"<html>")):
        with pytest.raises(local_llm.LocalServerError, match="did not answer like"):
            local_llm.list_models(OLLAMA_CONFIG)


@pytest.mark.parametrize(
    ("model", "names", "expected"),
    [
        ("llama3.2", ["llama3.2"], True),
        ("llama3.2", ["llama3.2:latest"], True),
        ("llama3.2:latest", ["llama3.2:latest"], True),
        ("llama3.2", ["llama3.2:1b"], False),
        ("llama3.2", [], False),
    ],
    ids=["exact", "latest-tag-implied", "tag-given", "different-tag", "none-installed"],
)
@pytest.mark.unit
def test_model_is_listed_accepts_the_default_latest_tag(model, names, expected):
    assert local_llm.model_is_listed(model, names) is expected


@pytest.mark.unit
def test_check_connection_reports_field_problems_without_calling_the_server():
    with mock.patch.object(local_llm.urllib.request, "urlopen") as urlopen:
        ready, message = local_llm.check_connection(OLLAMA_CONFIG | {"model": ""})

    assert (ready, message) == (False, "Enter the name of the model to use.")
    urlopen.assert_not_called()


@pytest.mark.unit
def test_check_connection_reports_an_unreachable_server():
    failure = urllib.error.URLError("connection refused")
    with mock.patch.object(local_llm.urllib.request, "urlopen", side_effect=failure):
        ready, message = local_llm.check_connection(OLLAMA_CONFIG)

    assert ready is False
    assert message.startswith("Could not reach Ollama at http://localhost:11434.")
    assert "connection refused" in message


@pytest.mark.unit
def test_check_connection_lists_installed_models_when_the_chosen_one_is_missing():
    with fake_server({"models": [{"name": "qwen2.5:7b"}, {"name": "phi4:latest"}]}):
        ready, message = local_llm.check_connection(OLLAMA_CONFIG)

    assert ready is False
    assert message == (
        'Connected to Ollama, but the model "llama3.2" is not available there. Available models: qwen2.5:7b, phi4:latest.'
    )


@pytest.mark.unit
def test_check_connection_says_when_no_model_is_installed():
    with fake_server({"models": []}):
        ready, message = local_llm.check_connection(OLLAMA_CONFIG)

    assert ready is False
    assert message == (
        'Connected to Ollama, but the model "llama3.2" is not available there. No models are installed there yet.'
    )


@pytest.mark.unit
def test_check_connection_is_ready_when_the_server_has_the_model():
    with fake_server({"models": [{"name": "llama3.2:latest"}]}):
        ready, message = local_llm.check_connection(OLLAMA_CONFIG)

    assert (ready, message) == (True, 'Ready: Ollama at http://localhost:11434 has the model "llama3.2".')


@pytest.mark.unit
def test_litellm_model_for_ollama_points_litellm_at_the_local_server():
    assert local_llm.litellm_model(OLLAMA_CONFIG) == (
        "ollama/llama3.2",
        {
            "model_list": [
                {
                    "model_name": "ollama/llama3.2",
                    "litellm_params": {"model": "ollama/llama3.2", "api_base": "http://localhost:11434"},
                }
            ],
            "router_kwargs": {"timeout": local_llm.REQUEST_TIMEOUT_SECONDS},
        },
    )


@pytest.mark.unit
def test_litellm_model_gives_local_requests_longer_than_paperqas_60_second_default():
    from lmi.llms import LiteLLMModel

    for config in (OLLAMA_CONFIG, COMPATIBLE_CONFIG):
        name, model_config = local_llm.litellm_model(config)
        model = LiteLLMModel(name=name, config=model_config)

        assert model.config["router_kwargs"]["timeout"] == local_llm.REQUEST_TIMEOUT_SECONDS > 60


@pytest.mark.unit
def test_litellm_model_timeout_reaches_each_request_and_keeps_paperqas_retries():
    # fhlmi 1.x turns the config into one ModelSpec per model, defaulting to 60 seconds and 3 retries.
    # Older fhlmi (0.x) has no ModelSpec and passes router_kwargs straight to LiteLLM's Router instead.
    model_spec = pytest.importorskip("lmi.config").ModelSpec

    for config in (OLLAMA_CONFIG, COMPATIBLE_CONFIG):
        _, model_config = local_llm.litellm_model(config)
        spec = model_spec.from_legacy_params(
            model_config["model_list"][0]["litellm_params"], model_config["router_kwargs"]
        )

        assert spec.timeout == local_llm.REQUEST_TIMEOUT_SECONDS
        assert spec.max_retries == 3


@pytest.mark.unit
def test_litellm_model_for_an_openai_compatible_server_adds_a_placeholder_key():
    name, config = local_llm.litellm_model(COMPATIBLE_CONFIG)

    assert name == "openai/qwen2.5"
    assert config["model_list"][0]["litellm_params"] == {
        "model": "openai/qwen2.5",
        "api_base": "http://localhost:1234/v1",
        "api_key": local_llm.PLACEHOLDER_API_KEY,
    }


@pytest.mark.integration
def test_paperqa_builds_the_search_agent_on_the_local_server_with_its_timeout():
    # The planned-search agent sends its requests through the agent model's router (#174).
    from aviary.core import ToolSelector
    from paperqa import Settings

    name, config = local_llm.litellm_model(OLLAMA_CONFIG)
    settings = Settings(agent={"agent_llm": name, "agent_llm_config": config, "agent_type": "ToolSelector"})

    selector = settings.make_aviary_tool_selector("ToolSelector")
    router = settings.get_agent_llm().get_router()

    assert isinstance(selector, ToolSelector)
    assert router.model_list[0]["litellm_params"]["api_base"] == OLLAMA_CONFIG["address"]
    assert router.timeout == local_llm.REQUEST_TIMEOUT_SECONDS


@pytest.mark.unit
def test_describe_answer_model_names_the_local_model_or_the_hosted_default():
    assert local_llm.describe_answer_model(OLLAMA_CONFIG, "gpt-4o-mini") == (
        "Answers come from the local model llama3.2 (Ollama at http://localhost:11434)."
    )
    assert local_llm.describe_answer_model(None, "gpt-4o-mini") == "Answers come from OpenAI (gpt-4o-mini)."


# Turning off thinking


THINKING_OFF_CONFIG = OLLAMA_CONFIG | {"turn_off_thinking": True}


@pytest.mark.unit
def test_clean_config_keeps_thinking_off_only_when_it_is_asked_for():
    assert local_llm.clean_config("ollama", "http://localhost:11434", "llama3.2", True) == THINKING_OFF_CONFIG
    assert local_llm.clean_config("ollama", "http://localhost:11434", "llama3.2", False) == OLLAMA_CONFIG


@pytest.mark.unit
def test_load_config_reads_thinking_off_and_files_saved_before_it_existed(tmp_path):
    path = tmp_path / "local_llm.json"
    local_llm.save_config(THINKING_OFF_CONFIG, path)
    assert local_llm.load_config(path) == THINKING_OFF_CONFIG

    local_llm.save_config(OLLAMA_CONFIG | {"turn_off_thinking": "yes", "extra": 1}, path)
    assert local_llm.load_config(path) == OLLAMA_CONFIG


@pytest.mark.unit
def test_litellm_model_turns_thinking_off_the_way_each_server_takes_it():
    def params(config):
        return local_llm.litellm_model(config | {"turn_off_thinking": True})[1]["model_list"][0]["litellm_params"]

    assert params(OLLAMA_CONFIG)["think"] is False
    assert params(COMPATIBLE_CONFIG)["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


# Embedding and picture models


@pytest.mark.unit
def test_litellm_embedding_points_paperqa_at_the_local_server():
    from paperqa import Settings

    for config, name in ((OLLAMA_CONFIG, "ollama/llama3.2"), (COMPATIBLE_CONFIG, "openai/qwen2.5")):
        model_name, model_config = local_llm.litellm_embedding(config)
        model = Settings(embedding=model_name, embedding_config=model_config).get_embedding_model()

        assert model.name == name
        assert model.router.model_list[0]["litellm_params"]["api_base"] == config["address"]
        # lmi's own limit is two minutes for 16 passages, too short for a model without a graphics card.
        assert model.config["kwargs"] == {"timeout": local_llm.REQUEST_TIMEOUT_SECONDS, "num_retries": 3}
        assert model.config["batch_size"] == local_llm.EMBEDDING_BATCH_SIZE < 16


@pytest.mark.unit
def test_litellm_picture_model_lets_a_pdfs_pictures_wait_their_turn():
    name, config = local_llm.litellm_picture_model(THINKING_OFF_CONFIG)

    assert name == "ollama/llama3.2"
    assert config["model_list"][0]["litellm_params"]["think"] is False
    assert config["router_kwargs"] == {"timeout": local_llm.PICTURE_TIMEOUT_SECONDS}
    assert local_llm.PICTURE_TIMEOUT_SECONDS > local_llm.REQUEST_TIMEOUT_SECONDS


@pytest.mark.parametrize("config", [OLLAMA_CONFIG, COMPATIBLE_CONFIG])
@pytest.mark.unit
def test_litellm_picture_model_caps_the_length_of_a_description(config):
    def params(make):
        return make(config)[1]["model_list"][0]["litellm_params"]

    # A small model that starts repeating itself wrote over 11,000 tokens until the timeout (#259); a description
    # that served took under 500.
    assert params(local_llm.litellm_picture_model)["max_tokens"] == local_llm.PICTURE_REPLY_TOKENS
    assert 500 < local_llm.PICTURE_REPLY_TOKENS <= 1024
    # Room for the cap in the context Ollama is given for a picture.
    assert local_llm.PICTURE_REPLY_TOKENS <= local_llm.PROMPT_AND_REPLY_TOKENS
    # Answers are not cut short.
    assert "max_tokens" not in params(local_llm.litellm_model)


@pytest.mark.parametrize("make", [local_llm.litellm_model, local_llm.litellm_embedding, local_llm.litellm_picture_model])
@pytest.mark.parametrize("config", [OLLAMA_CONFIG, COMPATIBLE_CONFIG])
@pytest.mark.unit
def test_read_config_gets_back_the_details_the_model_config_was_made_from(make, config):
    assert local_llm.read_config(*make(config)) == config


@pytest.mark.parametrize("config", [OLLAMA_CONFIG, COMPATIBLE_CONFIG])
@pytest.mark.unit
def test_read_config_gets_back_thinking_off(config):
    config = config | {"turn_off_thinking": True}

    assert local_llm.read_config(*local_llm.litellm_model(config)) == config


@pytest.mark.parametrize("model_config", [None, {}, {"model_list": []}, {"rate_limit": {"gpt-4o-mini": "1 per 1 minute"}}])
@pytest.mark.unit
def test_a_config_without_a_server_is_not_local(model_config):
    assert local_llm.server_address(model_config) is None
    assert local_llm.read_config("gpt-4o-mini", model_config) is None
    assert local_llm.is_local(model_config) is False
    assert local_llm.is_local(local_llm.litellm_model(OLLAMA_CONFIG)[1]) is True


@pytest.mark.unit
def test_describe_model_names_the_model_and_its_server():
    assert local_llm.describe_model(OLLAMA_CONFIG) == "llama3.2 (Ollama at http://localhost:11434)"


# Context length


def local_settings(chunk_chars=5000, **parsing):
    from paperqa import Settings

    name, config = local_llm.litellm_model(OLLAMA_CONFIG)
    embedding, embedding_config = local_llm.litellm_embedding(OLLAMA_CONFIG)
    pictures, picture_config = local_llm.litellm_picture_model(OLLAMA_CONFIG)
    return Settings(
        llm=name,
        llm_config=config,
        summary_llm=name,
        summary_llm_config=local_llm.litellm_model(OLLAMA_CONFIG)[1],
        embedding=embedding,
        embedding_config=embedding_config,
        agent={"agent_llm": name, "agent_llm_config": local_llm.litellm_model(OLLAMA_CONFIG)[1]},
        parsing={
            "reader_config": {"chunk_chars": chunk_chars, "overlap": 250},
            "multimodal": False,
            "enrichment_llm": pictures,
            "enrichment_llm_config": picture_config,
        }
        | parsing,
    )


def context_of(model_config):
    return model_config["model_list"][0]["litellm_params"].get("num_ctx")


@pytest.mark.parametrize("chunk_chars", [2000, 5000, 9000, 20000])
@pytest.mark.unit
def test_fit_context_leaves_room_for_the_chosen_passage_size(chunk_chars):
    settings = local_settings(chunk_chars)

    local_llm.fit_context(settings)

    # Dense text, such as a table, makes a token of about three characters.
    passage = chunk_chars / 3
    assert context_of(settings.embedding_config) >= passage
    assert context_of(settings.summary_llm_config) >= passage + 2000
    # One length for all three answer roles, because Ollama loads the model again each time it changes.
    assert context_of(settings.llm_config) == context_of(settings.summary_llm_config)
    assert context_of(settings.agent.agent_llm_config) == context_of(settings.summary_llm_config)
    assert context_of(settings.llm_config) >= 8192
    assert context_of(settings.parsing.enrichment_llm_config) >= 8192


@pytest.mark.unit
def test_fit_context_leaves_more_room_when_passages_carry_pictures():
    from paperqa.settings import MultimodalOptions

    plain, pictures = local_settings(), local_settings(multimodal=MultimodalOptions.ON_WITHOUT_ENRICHMENT)
    local_llm.fit_context(plain)
    local_llm.fit_context(pictures)

    assert context_of(pictures.llm_config) > context_of(plain.llm_config)


@pytest.mark.unit
def test_fit_context_sends_nothing_to_servers_that_set_their_own_length():
    from paperqa import Settings

    name, config = local_llm.litellm_model(COMPATIBLE_CONFIG)
    settings = Settings(llm=name, llm_config=config, parsing={"reader_config": {"chunk_chars": 5000, "overlap": 250}})
    before = json.dumps(config)

    local_llm.fit_context(settings)

    assert json.dumps(settings.llm_config) == before
    # An OpenAI model has no model list to change.
    assert not settings.embedding_config
    assert not settings.summary_llm_config


# Checking embedding and picture models


def fake_replies(*replies):
    """Stand in for urlopen, giving each reply in turn: JSON, or an error to raise."""
    return mock.patch.object(
        local_llm.urllib.request,
        "urlopen",
        side_effect=[
            reply if isinstance(reply, Exception) else io.BytesIO(json.dumps(reply).encode("utf-8")) for reply in replies
        ],
    )


def http_error(message):
    return urllib.error.HTTPError("http://x", 400, "Bad Request", {}, io.BytesIO(message.encode("utf-8")))


def sent(urlopen, number):
    request = urlopen.call_args_list[number].args[0]
    return request.full_url, json.loads(request.data)


HAS_MODEL = {"models": [{"name": "llama3.2:latest"}]}
COMPATIBLE_HAS_MODEL = {"data": [{"id": "qwen2.5"}]}


@pytest.mark.unit
def test_check_embedding_asks_ollama_to_embed_a_word_and_then_a_whole_passage():
    with fake_replies(HAS_MODEL, {"embeddings": [[0.1, 0.2]]}, {"embeddings": [[0.1, 0.2]]}) as urlopen:
        ready, message = local_llm.check_embedding(OLLAMA_CONFIG, 5000)

    assert ready is True
    assert message == (
        'Ready: Ollama at http://localhost:11434 has the model "llama3.2", and it returned embeddings for a whole passage.'
    )
    url, body = sent(urlopen, 2)
    assert url == "http://localhost:11434/api/embed"
    assert body["model"] == "llama3.2"
    assert len(body["input"][0]) == 5000
    # So a passage the model cannot read whole is an error here, not cut short without a word.
    assert body["truncate"] is False
    assert body["options"]["num_ctx"] >= 5000 / 3


@pytest.mark.unit
def test_check_embedding_asks_an_openai_compatible_server_the_openai_way():
    reply = {"data": [{"embedding": [0.1]}]}
    with fake_replies(COMPATIBLE_HAS_MODEL, reply, reply) as urlopen:
        ready, _message = local_llm.check_embedding(COMPATIBLE_CONFIG, 3000)

    assert ready is True
    url, body = sent(urlopen, 2)
    assert url == "http://localhost:1234/v1/embeddings"
    assert set(body) == {"model", "input"}


@pytest.mark.unit
def test_check_embedding_reports_a_missing_model_without_asking_for_embeddings():
    with fake_replies({"models": []}) as urlopen:
        ready, message = local_llm.check_embedding(OLLAMA_CONFIG, 5000)

    assert ready is False
    assert "not available there" in message
    assert urlopen.call_count == 1


@pytest.mark.parametrize(
    "reply",
    [http_error("does not support embeddings"), {"embeddings": []}, {"unexpected": 1}, {"embeddings": [[]]}, ["list"]],
    ids=["refused", "empty", "other-reply", "empty-vector", "not-an-object"],
)
@pytest.mark.unit
def test_check_embedding_says_when_the_model_returns_no_embeddings(reply):
    with fake_replies(HAS_MODEL, reply):
        ready, message = local_llm.check_embedding(OLLAMA_CONFIG, 5000)

    assert ready is False
    assert 'the model "llama3.2" did not return embeddings' in message
    if isinstance(reply, Exception):
        assert "does not support embeddings" in message


@pytest.mark.unit
def test_check_embedding_says_when_a_whole_passage_is_too_long_for_the_model():
    with fake_replies(HAS_MODEL, {"embeddings": [[0.1]]}, http_error("input length exceeds the context length")):
        ready, message = local_llm.check_embedding(OLLAMA_CONFIG, 5000)

    assert ready is False
    assert "could not embed a whole passage of 5,000 characters" in message
    assert "Chunk size" in message
    assert "exceeds the context length" in message


@pytest.mark.unit
def test_check_pictures_accepts_an_ollama_model_that_can_see():
    with fake_replies(HAS_MODEL, {"capabilities": ["completion", "vision"]}) as urlopen:
        ready, message = local_llm.check_pictures(OLLAMA_CONFIG)

    assert ready is True
    assert message.endswith('has the model "llama3.2", and it can read pictures.')
    assert sent(urlopen, 1) == ("http://localhost:11434/api/show", {"model": "llama3.2"})


@pytest.mark.unit
def test_check_pictures_turns_down_an_ollama_model_that_only_reads_text():
    with fake_replies(HAS_MODEL, {"capabilities": ["completion", "tools"]}):
        ready, message = local_llm.check_pictures(OLLAMA_CONFIG)

    assert ready is False
    assert 'the model "llama3.2" cannot read pictures' in message


@pytest.mark.unit
def test_check_pictures_sends_an_openai_compatible_server_a_small_picture():
    with fake_replies(COMPATIBLE_HAS_MODEL, {"choices": [{"message": {"content": "grey"}}]}) as urlopen:
        ready, _message = local_llm.check_pictures(COMPATIBLE_CONFIG)

    assert ready is True
    url, body = sent(urlopen, 1)
    assert url == "http://localhost:1234/v1/chat/completions"
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,iVBOR")


@pytest.mark.parametrize("reply", [http_error("image input is not supported"), {"unexpected": 1}])
@pytest.mark.unit
def test_check_pictures_says_when_a_server_refuses_the_picture(reply):
    with fake_replies(COMPATIBLE_HAS_MODEL, reply):
        ready, message = local_llm.check_pictures(COMPATIBLE_CONFIG)

    assert ready is False
    assert 'the model "qwen2.5" cannot read pictures' in message


@pytest.mark.unit
def test_check_pictures_reports_an_unreachable_server():
    with fake_replies(urllib.error.URLError("connection refused")):
        ready, message = local_llm.check_pictures(OLLAMA_CONFIG)

    assert ready is False
    assert "Could not reach Ollama" in message


@pytest.mark.unit
def test_check_pictures_says_when_the_server_stops_answering():
    with fake_replies(HAS_MODEL, TimeoutError("timed out")):
        ready, message = local_llm.check_pictures(OLLAMA_CONFIG)

    assert ready is False
    assert "timed out" in message
