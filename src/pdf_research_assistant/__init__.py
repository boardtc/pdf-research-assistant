"""PDF Research Assistant package."""

import os

# LiteLLM loads a .env of its own accord when it is imported, sometimes searching up from the current folder, which
# from a worktree finds another checkout's real key and folders (#186). Only the project's own .env is used, loaded
# in bootstrap.py and libraries.py. LiteLLM uses this setting for nothing else.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

