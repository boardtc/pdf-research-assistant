from pathlib import Path

import pytest
from paperqa import Settings
from paperqa.settings import IndexSettings, MultimodalOptions

from pdf_research_assistant import local_llm, openai_use, settings_groups

pytestmark = pytest.mark.unit

LOCAL = {"provider": "ollama", "address": "http://localhost:11434", "model": "a-model"}


def make_settings(*local_roles, media=False, config=LOCAL):
    """Return PaperQA settings with OpenAI for every model but these roles."""
    settings = Settings(
        llm="gpt-4o-mini",
        summary_llm="gpt-4o-mini",
        agent={"agent_llm": "gpt-4o-mini", "index": IndexSettings(paper_directory=Path("papers"))},
        parsing={"multimodal": media},
    )
    if "answers" in local_roles:
        name, model_config = local_llm.litellm_model(config)
        settings.llm = settings.summary_llm = settings.agent.agent_llm = name
        settings.llm_config = settings.summary_llm_config = settings.agent.agent_llm_config = model_config
    if "embedding" in local_roles:
        settings_groups.get_setting("embedding").write(settings, config)
    if "pictures" in local_roles:
        settings_groups.get_setting("enrichment_llm").write(settings, config)
    return settings


ENRICHED = MultimodalOptions.ON_WITH_ENRICHMENT
UNENRICHED = MultimodalOptions.ON_WITHOUT_ENRICHMENT
QUESTION = "the question and the passages found in your PDFs"
CITATIONS = "text from the first pages of any PDF the paper list gives no citation for"
PICTURES = "every picture in them, with the text around it"
PDF_TEXT = "the text of the PDFs being indexed"


@pytest.mark.parametrize(
    ("local", "media", "asking", "rebuilding"),
    [
        ((), False, [QUESTION], [PDF_TEXT]),
        ((), ENRICHED, [f"{QUESTION}, with their pictures"], [PDF_TEXT, PICTURES]),
        ((), UNENRICHED, [f"{QUESTION}, with their pictures"], [PDF_TEXT]),
        (("answers",), False, ["the question and the model's search phrases"], [PDF_TEXT]),
        (("embedding",), False, [QUESTION], [CITATIONS]),
        (("answers", "embedding"), False, [], []),
        (("answers", "embedding"), UNENRICHED, [], []),
        (("answers", "embedding"), ENRICHED, [], ["every picture in the PDFs being indexed, with the text around it"]),
        (("answers", "embedding", "pictures"), ENRICHED, [], []),
        (("pictures",), ENRICHED, [f"{QUESTION}, with their pictures"], [PDF_TEXT]),
    ],
)
def test_lists_what_goes_to_openai_for_each_mix_of_models(local, media, asking, rebuilding):
    settings = make_settings(*local, media=media)

    assert openai_use.sent_when_asking(settings) == asking
    assert openai_use.sent_when_rebuilding(settings) == rebuilding


def test_exhaustive_search_sends_every_passage_and_needs_no_embedding():
    assert openai_use.sent_when_asking(make_settings(), exhaustive=True) == ["the question and every passage in scope"]
    assert openai_use.sent_when_asking(make_settings(media=UNENRICHED), exhaustive=True) == [
        "the question and every passage in scope, with their pictures"
    ]
    assert openai_use.sent_when_asking(make_settings("answers"), exhaustive=True) == []


def test_describe_says_plainly_that_nothing_is_sent():
    assert openai_use.describe(make_settings("answers", "embedding")) == (
        "**Sent to OpenAI:** nothing, with the settings in use."
    )


def test_describe_says_what_is_sent_when_asking_and_when_rebuilding():
    assert openai_use.describe(make_settings()) == (
        f"**Sent to OpenAI:** when you ask, {QUESTION}; when you rebuild the index, {PDF_TEXT}."
    )
    assert openai_use.describe(make_settings("answers", "embedding", media=ENRICHED)) == (
        "**Sent to OpenAI:** when you ask, nothing; when you rebuild the index, every picture in the PDFs being "
        "indexed, with the text around it."
    )


def test_describe_rebuild_covers_the_rebuild_alone():
    assert openai_use.describe_rebuild(make_settings()) == f"Sent to OpenAI: {PDF_TEXT}"
    assert openai_use.describe_rebuild(make_settings("answers", "embedding")) == "Sent to OpenAI: nothing"


def test_a_local_server_setting_that_points_at_openai_counts_as_openai():
    config = {"provider": "openai_compatible", "address": "https://api.openai.com/v1", "model": "gpt-4o-mini"}

    assert openai_use.sent_when_asking(make_settings("answers", "embedding", config=config)) == [QUESTION]


@pytest.mark.parametrize(
    ("address", "warned"),
    [
        ("http://localhost:11434", False),
        ("http://127.0.0.1:11434", False),
        ("http://127.0.0.2:11434", False),
        ("http://[::1]:11434", False),
        ("http://192.168.1.20:11434", True),
        ("https://models.example.com", True),
    ],
)
def test_describe_points_out_a_server_on_another_computer(address, warned):
    text = openai_use.describe(make_settings("answers", "embedding", config=LOCAL | {"address": address}))

    assert (f"{address}, which is not this computer" in text) is warned
    assert text.count(address) == (1 if warned else 0)


def test_a_picture_server_counts_only_when_pictures_are_described():
    settings = make_settings("answers", "embedding")
    settings_groups.get_setting("enrichment_llm").write(settings, LOCAL | {"address": "http://192.168.1.20:11434"})
    assert "192.168.1.20" not in openai_use.describe(settings)

    settings.parsing.multimodal = ENRICHED
    assert "192.168.1.20" in openai_use.describe(settings)
