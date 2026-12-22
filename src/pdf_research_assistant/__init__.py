"""PDF Research Assistant package.

Every process the app starts imports this before LiteLLM: the Streamlit page, the `pdf-research` command, and the
query, exhaustive search and rebuild processes. Scripts run by path import it first for that reason.
"""

import os

# LiteLLM loads a .env of its own accord when it is imported, sometimes searching up from the current folder, which
# from a worktree finds another checkout's real key and folders (#186). Only the project's own .env is used, loaded
# in bootstrap.py and libraries.py. LiteLLM uses this setting for nothing else.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

# Tells LiteLLM to use the copy of its price list that comes with it instead of fetching the latest from GitHub.
LOCAL_PRICE_LIST_ENV = "LITELLM_LOCAL_MODEL_COST_MAP"


def use_local_price_list(environ=os.environ) -> None:
    """Have LiteLLM use the copy of its price list that comes with it, unless the environment already says.

    LiteLLM fetches the whole list from GitHub when it is imported, and lmi looks up the embedding model's size in it
    each time PaperQA makes the model: once for each question, and once for each PDF a rebuild indexes. On a network
    where each fetch first waits 5 seconds on each of 4 IPv6 addresses that never answer, each fetch took about 20
    seconds: 20.3 seconds a PDF in a rebuild (#260), and 43 seconds for a query process to answer a question from a
    stand-in for OpenAI, against 4 to 6 with this set (#263). The copy is updated with each LiteLLM release, so costs
    are worked out from the prices of the installed LiteLLM.
    """
    environ.setdefault(LOCAL_PRICE_LIST_ENV, "True")


use_local_price_list()
