# Files and internals

How the project is laid out, the files it writes, and the environment variables it reads. For what each setting does, see the [settings reference](settings.md). For the tests, see [TESTING.md](../TESTING.md).

## Commands

Running `python -m pip install -e .` installs this project in editable mode.

That does two useful things:

- it makes the `pdf_research_assistant` package importable in your current Python environment
- it creates the `pdf-research` and `pdf-research-rebuild` console commands defined in `pyproject.toml`

These are three ways to run the rebuild flow:

- Installed console command:
  `pdf-research-rebuild`
- Module form:
  `python -m pdf_research_assistant.rebuild`
- Direct file path form:
  `python src/pdf_research_assistant/rebuild.py`

The first is the normal user-facing command. The second is a Python module form many developers prefer. The third is the old-school "run this file directly" form.

## Project layout

This project uses a standard Python `src` layout.

- `src/pdf_research_assistant/` contains the application code
- `tests/` contains the test suite (see [TESTING.md](../TESTING.md))
- `docs/` contains this file and the [settings reference](settings.md)
- `pyproject.toml` defines dependencies and the `pdf-research` and `pdf-research-rebuild` commands

The `pdf_research_assistant` folder under `src` is the importable package, so code uses imports such as `from pdf_research_assistant.bootstrap import build_settings`.

The modules in `src/pdf_research_assistant/`:

| Module | What it does |
| --- | --- |
| `__init__.py` | Sets `LITELLM_LOCAL_MODEL_COST_MAP` and `LITELLM_MODE` before LiteLLM is imported, and hides LiteLLM's callback-limit warning (see [Environment variables](#environment-variables)) |
| `app.py` | The Streamlit page |
| `cli.py` | The `pdf-research` command line |
| `rebuild.py` | The `pdf-research-rebuild` command, also run by the app's rebuild button |
| `rebuild_client.py` | Starts a rebuild from the app and follows its progress |
| `rebuild_estimate.py` | The rough cost and time of a rebuild, from a quick local read of the PDFs still to index |
| `identical_pdfs.py` | Finds PDFs that are byte-identical copies of one another, for the rebuild estimate |
| `bootstrap.py` | Reads `.env`, finds the PDFs and the index of the library in use, and builds the PaperQA settings everything else uses |
| `libraries.py` | Libraries in `libraries.json`: adding, removing and switching, and each library's index folder |
| `index_folders.py` | Which PDF folder a library's indexes are named after, so an index is kept when its PDF folder moves |
| `paper_list.py` | Hands PaperQA the paper list's rows when it indexes PDFs, keyed by each path as PaperQA looks it up (with backslashes on Windows) and keeping each row's citation as written |
| `pdf_parser.py` | Reads PDFs, with a fallback for some PDFs whose fonts the usual reader cannot decode, and a second reading of ProQuest Ebook Central chapters whose italic words and citation years the usual reader moves to the end of the line |
| `query_once.py` | Answers one question in its own process, for the app and the CLI |
| `quote_check.py` | Checks that text an answer puts in quote marks is word for word in the passages, and unquotes it when it is not |
| `query_client.py` | Starts the next question's process ahead of time, so PaperQA is already loaded when the question is asked |
| `exhaustive.py` | Exhaustive search: checks every chunk of every paper in scope, in its own process |
| `exhaustive_client.py` | Plans, starts and follows exhaustive runs for the app and the CLI |
| `settings_groups.py` | Lists every sidebar setting, which group it is in, and its allowed values |
| `saved_settings.py` | Saves the sidebar choices to `saved_settings.json` and applies them whenever settings are built |
| `quality_presets.py` | The quality presets |
| `answer_templates.py` | The answer templates |
| `grounding_modes.py` | The grounding modes |
| `prompt_hooks.py` | The before-answer prompt |
| `rate_profiles.py` | The speed limits profiles, and how long a request may wait for the rate limiter |
| `estimate.py` | The `Next question:` cost and time estimate |
| `costs.py` | Shows a cost in dollars the same way in the app and the CLI |
| `research_presets.py` | Research presets, and their import and export |
| `local_llm.py` | Local models: the answer model's details in `local_llm.json`, the connection checks, and the PaperQA settings and context length for each local model |
| `openai_use.py` | Works out what the settings in use send to OpenAI, for the **Sent to OpenAI** line |
| `index_names.py` | Friendly names for index folders |
| `index_record.py` | Remembers the settings of the last built index, for the changed-settings warning |
| `scope_change.py` | Works out which PDFs a change to the paper list or **Search subfolders** would add to or remove from the index, for the warning before the scope is saved |
| `saved_answers.py` | Keeps each answer for **Search previous answers**, searches them, and deletes one with the pictures only it shows |

`query_once.py`, `exhaustive.py` and the `*_client.py` modules are internal helpers used by the app and CLI; they are not intended as separate user entry points.

## Environment variables

The app and CLI read settings from environment variables and load values from the `.env` in the project folder when present. A variable that is already set wins over `.env`, and a `.env` in any other folder is ignored, so a copy of the project inside another one (such as a Git worktree) needs its own.

By default, `INDEX_DIR` and `MANIFEST_PATH` are resolved relative to the repository root, so the project can be moved without changing code. `PAPER_DIR` can point to any folder on your system using normal paths for your OS. If `manifest.csv` is present, it stores paths relative to that root folder. If `manifest.csv` is absent, the app indexes all PDFs under `PAPER_DIR`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI API key for PaperQA2; not needed when [every model is local](settings.md#what-is-sent-to-openai) | unset |
| `PAPER_DIR` | Common root folder containing your PDFs | required |
| `INDEX_DIR` | Optional override for where the local PaperQA index is stored | `<repo-root>/index` |
| `MANIFEST_PATH` | Optional CSV manifest of allowed PDFs | `<repo-root>/manifest.csv` |
| `PDF_RESEARCH_LIBRARIES_FILE` | Where `libraries.json` is kept; the tests point it elsewhere | `<repo-root>/libraries.json` |
| `PDF_RESEARCH_LIBRARY` | The library the query and exhaustive processes use instead of the one in `libraries.json`; `pdf-research --library` sets it for the processes it starts | unset |
| `PDF_RESEARCH_ASSISTANT_SYNC_DIR` | Optional destination folder for post-push copies of `.env`, `manifest.csv`, and your private `windows-helper-commands.md` notes | unset |
| `LITELLM_LOCAL_MODEL_COST_MAP` | LiteLLM's own: `True` uses the price list that comes with LiteLLM instead of fetching the latest from GitHub, so costs are worked out from the prices of the installed LiteLLM, which each release updates. The package sets it to `True` unless it is already set, before LiteLLM is imported, in every process the app starts: the Streamlit page, `pdf-research`, and the query, exhaustive search and rebuild processes. The fetch was made when LiteLLM was imported, once for every PDF indexed (#260) and once for each question (#263), and took about 20 seconds each time on a network whose IPv6 connections never answer. Set it to `False` to use the latest prices, with that delay | unset, `True` in the app's processes |

The package also keeps one LiteLLM warning out of the output, `Cannot add callback - would exceed MAX_CALLBACKS limit`. PaperQA makes new model clients for each PDF, and each adds its callbacks to lists that LiteLLM stops adding to at 100, so a rebuild of a large library printed it dozens of times though nothing had gone wrong (#265). The limit itself is unchanged, and LiteLLM's own `LITELLM_MAX_CALLBACKS` still sets it.

See `.env.example` for the expected keys. Leave `INDEX_DIR` and `MANIFEST_PATH` unset to use the repo-root defaults.

If `PDF_RESEARCH_ASSISTANT_SYNC_DIR` is set, the tracked `post-push` hook copies `.env` and `manifest.csv` when present. It also copies `windows-helper-commands.md` if you created a private local version for your own use.

The app automatically ignores the broken loopback proxy placeholder `127.0.0.1:9` if it appears in `HTTP_PROXY`, `HTTPS_PROXY`, or `ALL_PROXY`.

## Which PDFs are in scope

- The search index is stored in the folder set by `INDEX_DIR`, or in `INDEX_DIR/libraries/<name>/` for a [library](settings.md#libraries) added in the app.
- If `manifest.csv` exists, the app uses it to decide which PDFs are in scope and which metadata to use, unless you choose **All PDFs in the folder** under [Which PDFs are searched](settings.md#which-pdfs-are-searched).
- If `manifest.csv` does not exist, the app indexes all PDFs under `PAPER_DIR`, subfolders included unless you turn **Search subfolders** off.
- If you change `MANIFEST_PATH` to a narrower manifest while keeping the same `PAPER_DIR` and `INDEX_DIR`, the next rebuild removes the other papers from that index (questions search the index as it is, so they keep finding them until then). Add a [library](settings.md#libraries) for a subset instead: it has its own index folder.

## Files the app writes

These are created as you use the app. The ones in the project folder are ignored by Git. The library's index folder is `INDEX_DIR` for the first [library](settings.md#libraries) and `INDEX_DIR/libraries/<name>/` for each library added in the app, so each library has its own index and these files.

| File | Where | What it holds |
| --- | --- | --- |
| `saved_settings.json` | project folder | The answer settings, the library and index settings, with the details of a local embedding or picture model, and the scope (paper list, subfolders) chosen in the sidebar |
| `local_llm.json` | project folder | The local model that writes answers |
| `research_presets.json` | project folder | Research presets |
| `libraries.json` | project folder | The libraries (name, PDF folder, paper list, index folder) and the one in use; absent until a library is added, when the `.env` setup is the only library |
| `exhaustive_runs/` | project folder | One folder per exhaustive search run |
| `index_names.json` | the library's index folder | Friendly index names |
| `last_index.json` | the library's index folder | The settings of the last built index, for the changed-settings warning, and the folder it is named after if its PDF folder has moved since |
| `index_folders.json` | the library's index folder | For each PDF folder the library has used, the folder its indexes are named after |
| `rebuild.log` | the library's index folder | Output of the last rebuild started from the app |
| `rebuild.stop` | the library's index folder | Written by **Stop rebuild** to ask a running rebuild to stop |
| `rebuild.cost.json` | the library's index folder | What the last rebuild started from the app cost by LiteLLM's price list, the usage its responses reported (calls, prompt and reply tokens) and the estimate for the PDFs it started, by kind of call |
| `rebuild.skipped.json` | the library's index folder | The PDFs that disappeared during the last rebuild started from the app, written as it goes; not there when none did |
| `page_counts.json` | the library's index folder | The page count of each PDF the rebuild estimate has counted, with its size and modification time, so the next estimate need not open it again |
| `pdf_hashes.json` | the library's index folder | The SHA-256 hash of each PDF that shares its size with another, with its size and modification time, so the next search for identical PDFs need not read it again |
| `answers/` | the library's index folder | Kept answers, for **Search previous answers**, with the pictures shown with them in `answers/pictures` |

## Windows notes

- The Streamlit `Copy answer` clipboard button is currently Windows-only. Core indexing and querying work on Windows, macOS, and Linux.
- [`windows-helper-commands.example.md`](../windows-helper-commands.example.md) is a safe-to-share template of optional PowerShell commands for checking index build progress and troubleshooting rebuilds. If you want a version with your own local paths ready to copy and paste, create `windows-helper-commands.md` from it.
