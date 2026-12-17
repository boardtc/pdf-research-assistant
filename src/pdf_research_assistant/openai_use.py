"""What the settings in use send to OpenAI, worked out from the models and servers on the PaperQA settings.

A question sends its text to the embedding model, and the passages found to the answer model. A rebuild sends each
PDF's text to the embedding model, the start of a PDF without a citation to the answer model, and with enrichment each
picture to the picture model. Whatever goes to a local server is left out.
"""

import ipaddress
from urllib.parse import urlparse

from pdf_research_assistant import local_llm, settings_groups


def host_of(address: str) -> str:
    return urlparse(address).hostname or ""


def goes_to_openai(model_config: dict | None) -> bool:
    """Return whether a model's requests go to OpenAI: no local server is set, or the one set is OpenAI's own."""
    address = local_llm.server_address(model_config)
    return address is None or host_of(address).endswith("openai.com")


def is_this_computer(address: str) -> bool:
    host = host_of(address)
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def answer_configs(settings: object) -> list[dict | None]:
    return [settings.llm_config, settings.summary_llm_config, settings.agent.agent_llm_config]


def answers_use_openai(settings: object) -> bool:
    return any(goes_to_openai(config) for config in answer_configs(settings))


def describes_pictures(settings: object) -> bool:
    """Return whether images and tables are on with enrichment."""
    return settings_groups.read_media_choice(settings) == "on_with_enrichment"


def sent_when_asking(settings: object, exhaustive: bool = False) -> list[str]:
    """Return what a question sends to OpenAI, or an empty list. Exhaustive search uses no embedding."""
    if answers_use_openai(settings):
        passages = "every passage in scope" if exhaustive else "the passages found in your PDFs"
        media = settings_groups.read_media_choice(settings) != settings_groups.MEDIA_OFF
        return [f"the question and {passages}{', with their pictures' if media else ''}"]
    if goes_to_openai(settings.embedding_config) and not exhaustive:
        return ["the question and the model's search phrases"]
    return []


def sent_when_rebuilding(settings: object) -> list[str]:
    """Return what a rebuild sends to OpenAI, or an empty list."""
    sent = []
    if goes_to_openai(settings.embedding_config):
        sent.append("the text of the PDFs being indexed")
    elif answers_use_openai(settings):
        sent.append("text from the first pages of any PDF the paper list gives no citation for")
    if describes_pictures(settings) and goes_to_openai(settings.parsing.enrichment_llm_config):
        owner = "them" if sent else "the PDFs being indexed"
        sent.append(f"every picture in {owner}, with the text around it")
    return sent


def other_computers(settings: object) -> list[str]:
    """Return the addresses of the model servers in use that are neither OpenAI's nor on this computer."""
    configs = [*answer_configs(settings), settings.embedding_config]
    if describes_pictures(settings):
        configs.append(settings.parsing.enrichment_llm_config)
    addresses = [local_llm.server_address(config) for config in configs if not goes_to_openai(config)]
    return list(dict.fromkeys(address for address in addresses if not is_this_computer(address)))


def describe(settings: object, exhaustive: bool = False) -> str:
    """Say in a line of Markdown what is sent to OpenAI, and name any model server that is on another computer."""
    asking, rebuilding = sent_when_asking(settings, exhaustive), sent_when_rebuilding(settings)
    if asking or rebuilding:
        line = (
            f"**Sent to OpenAI:** when you ask, {' and '.join(asking) or 'nothing'}; "
            f"when you rebuild the index, {' and '.join(rebuilding) or 'nothing'}."
        )
    else:
        line = "**Sent to OpenAI:** nothing, with the settings in use."
    for address in other_computers(settings):
        line += f" Your model server is at {address}, which is not this computer, so text is sent there."
    return line


def describe_rebuild(settings: object) -> str:
    """Say what a rebuild sends to OpenAI."""
    return f"Sent to OpenAI: {' and '.join(sent_when_rebuilding(settings)) or 'nothing'}"
