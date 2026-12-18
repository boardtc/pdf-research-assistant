# Testing

This project keeps test tooling separate from runtime dependencies so standard users do not need to install it.

## Install test dependencies

```powershell
python -m pip install -e .[dev]
```

This installs the package in editable mode together with the `dev` extras defined in `pyproject.toml`.

## Enable the pre-push test hook

This repository includes a versioned Git `pre-push` hook in `.githooks/pre-push` that runs the full test suite before each push.

Run this once in your local clone to tell Git to use the tracked hooks directory:

```powershell
git config core.hooksPath .githooks
```

After that, every `git push` from that clone will run:

```powershell
python -m pytest
```

If the tests fail, Git blocks the push. The full suite takes about 3 minutes on a Windows laptop (2 minutes 23 seconds for 2,538 tests on 18 Dec 2026), so expect `git push` to sit at "Running test suite before push..." for that long. pytest prints the time on its last line.

Important:

- The hook file is tracked in the repository, but `core.hooksPath` is a local Git setting stored in `.git/config`.
- That means forks and fresh clones do not automatically enable the hook unless the contributor runs `git config core.hooksPath .githooks`.
- To enforce tests for everyone regardless of local hook setup, use CI as well.

## GitHub Actions CI

This repository also runs the test suite in GitHub Actions on every push and pull request.

The workflow lives at `.github/workflows/tests.yml` and currently runs:

```powershell
python -m pytest
```

on a `windows-latest` runner with Python 3.11.

This CI workflow complements the local `pre-push` hook:

- the local hook gives feedback before a push leaves your machine
- GitHub Actions provides a consistent remote check for pushes and pull requests
- this repository uses the local `pre-push` hook as the primary before-push safeguard
- branch protection can require the `test` status check if you choose a PR-based workflow later

CI installs the newest versions the project allows, so it can run a newer PaperQA model client (`fhlmi`) than your own install. A few tests check behaviour that differs between versions and are skipped where they do not apply, which is why a local run may report one skipped test.

## Run all tests

```powershell
python -m pytest
```

## Test types

Every test has exactly one type, declared under `markers` in `pyproject.toml`. `--strict-markers` makes a misspelt type fail the run, and `test_every_test_has_one_type` in `tests/test_pytest_config.py` fails a full run, naming the tests, if any test has no type or two.

| Type | What it is | Tests (18 Dec 2026) | Time on its own |
| --- | --- | --- | --- |
| `unit` | One module on made-up input: no index built, no question asked, no process started, no network, files only in a temporary folder | 2,372 | about 50 seconds |
| `integration` | A real PaperQA index or question, a process the test starts, a local server, or Streamlit's `AppTest` | 166 | about 1 minute 40 seconds |

Run one type:

```powershell
python -m pytest -m unit
```

```powershell
python -m pytest -m integration
```

When every test in a file has the same type, the file says so once under its imports (`pytestmark = pytest.mark.unit`). Otherwise each test has its own `@pytest.mark.unit` or `@pytest.mark.integration`. To choose, ask whether the test builds a PaperQA index, asks a question through PaperQA, starts a process, starts a server or uses `AppTest`. If it does any of them it is `integration`, and otherwise it is `unit`.

Fixtures used by more than one file go in `tests/conftest.py`, and other shared helpers in `tests/helpers.py`.

## Integration tests

`tests\test_integration_tiny_pdf.py` indexes a real one-page PDF (`tests\fixtures\tiny-enthusiasm.pdf`) through the rebuild entry point, then runs exhaustive search and a Fast-preset question on it, checks the answer is kept for **Search previous answers**, checks that a PDF in a subfolder takes its citation from the paper list and that pictures are drawn at the app's sharpness, checks that building a second library leaves the first library's index alone, checks that a rebuild after one whose index write failed with "Access is denied" still finishes instead of waiting on the index's writer lock, and loads the real Streamlit page with Streamlit's `AppTest` to check that sidebar changes stick between runs as they do in a browser. It makes no API calls and needs no key: PaperQA's local `sparse` embedding replaces OpenAI embeddings, and the model returns a fixed reply through LiteLLM's `mock_response`.

`tests\test_integration_local_models.py` rebuilds an index and asks a question with every model local and no OpenAI key. A stand-in model server on this computer answers, and the test refuses and writes down every other address the process looks up, so it fails if anything would go to OpenAI. A second test puts one OpenAI model back and checks that the request is seen.

These tests are marked `integration` and run with the rest of the suite, including in the pre-push hook and CI. For a quicker run, run only the unit tests (see Test types).

To change the fixture's text, edit and run `tests\fixtures\make_tiny_pdf.py`. It needs `reportlab`, which is not a project dependency.

## Run one test file

Each module in `src\pdf_research_assistant` has a test file of the same name, `tests\test_<module>.py`, and `test_every_module_has_a_test_file_of_the_same_name` checks it. For example:

```powershell
python -m pytest tests\test_query_once.py
```

## Run one test file with verbose output

```powershell
python -m pytest -v tests\test_app.py
```

To run only the tests whose names match some words:

```powershell
python -m pytest tests\test_app.py -k "research_preset"
```

## Run coverage for one file

Point `--cov` at the module the test file covers:

```powershell
python -m pytest tests\test_query_once.py --cov=pdf_research_assistant.query_once --cov-branch --cov-report=term-missing
```

```powershell
python -m pytest tests\test_exhaustive.py --cov=pdf_research_assistant.exhaustive --cov-branch --cov-report=term-missing
```

## Run coverage for the whole project

`.coveragerc` holds the settings. It measures branches as well as lines, and it also counts the processes the tests start, such as rebuilds and questions, which plain pytest-cov misses. The run takes about twice as long as a normal one and uses much more memory, so don't run it alongside another test run.

```powershell
python -m pytest --cov --cov-config=.coveragerc --cov-report=term --cov-report=html
```

pytest-cov merges in what the processes the tests start recorded, so the report it prints at the end is complete. A `.coverage.*` file can be left behind afterwards. Delete it rather than run `python -m coverage combine`, which replaces the results with that file's alone.

`htmlcov\index.html` shows every file with the lines never run in red. `htmlcov\` and `.coverage*` are kept out of git.

On 18 Dec 2026 every module was at 99% or 100% (99% overall). The few lines not run were the `if __name__ == "__main__":` lines of modules that only run as their own process, and two `except: pass` clean-ups in `saved_answers.py`.

## Current test strategy

- Unit tests use `pytest` as the test runner.
- Coverage reporting uses `pytest-cov`.
- Mocking uses Python's built-in `unittest.mock`.
- No test calls OpenAI or any other paid API.

### Test files

| File | What it covers |
| --- | --- |
| `tests/conftest.py` | Shared setup for every test (see below) |
| `tests/test_app.py` | The Streamlit page, with fake Streamlit widgets (see below) |
| `tests/test_cli.py` | The `pdf-research` command line |
| `tests/test_bootstrap.py` | `.env` handling, the manifest, the index and building PaperQA settings |
| `tests/test_pdf_parser.py` | Reading PDFs, the font-encoding fallback and the moved-word fix |
| `tests/test_query_once.py` | Answering one question, its cost, the rate limiter wait, the missing-answer note, unquoting made-up quotes and fixing cut-short citation ids |
| `tests/test_query_client.py` | Starting the next question's process ahead of time and handing it the question |
| `tests/test_rebuild.py` | The `pdf-research-rebuild` command, including the cost estimate it prints first and the usage it reports after |
| `tests/test_rebuild_client.py` | Starting and following a rebuild from the app, and comparing its estimate with the usage OpenAI reported |
| `tests/test_rebuild_estimate.py` | The cost and time of a rebuild worked out before it starts: reading a few PDFs in the time allowed, the page counts kept between estimates, and the embedding, citation and picture parts of the cost |
| `tests/test_exhaustive.py` | Exhaustive search runs |
| `tests/test_exhaustive_client.py` | Planning, starting and following exhaustive runs |
| `tests/test_settings_groups.py` | The sidebar settings, their groups and allowed values |
| `tests/test_saved_settings.py` | Saving and applying the sidebar choices |
| `tests/test_quality_presets.py` | The quality presets |
| `tests/test_answer_templates.py` | The answer templates |
| `tests/test_grounding_modes.py` | The grounding modes |
| `tests/test_prompt_hooks.py` | The before-answer prompt |
| `tests/test_rate_profiles.py` | The speed limits profiles and the rate limiter wait, against PaperQA's real limiter |
| `tests/test_estimate.py` | The next-question estimate, including its fit to timed real questions |
| `tests/test_costs.py` | How a cost is shown in dollars |
| `tests/test_research_presets.py` | Research presets, import and export |
| `tests/test_local_llm.py` | Local models for answers, embeddings and pictures: their settings, connection checks, context length, thinking and request timeouts |
| `tests/test_openai_use.py` | What the page says is sent to OpenAI for each mix of models |
| `tests/test_integration_local_models.py` | A rebuild and a question with every model local and no key, sending nothing to OpenAI (integration) |
| `tests/test_index_names.py` | Friendly index names |
| `tests/test_libraries.py` | Libraries in `libraries.json`: the first library from `.env`, adding, removing and switching |
| `tests/test_libraries_app.py` | Two libraries with hand-written index files in the real Streamlit page: switching, Add library, the rebuild estimate, answer search and a question after switching, and one library whose PDF folder moves (integration) |
| `tests/test_index_folders.py` | Keeping a library's index when its PDF folder moves, and telling a moved folder from a different set of PDFs |
| `tests/test_index_record.py` | The record of the last built index's settings |
| `tests/test_saved_answers.py` | Keeping, searching and deleting previous answers, in a real PaperQA answers index |
| `tests/test_paper_list.py` | How PaperQA is given the paper list (`manifest.csv`): rows found by the path PaperQA looks up on Windows and elsewhere, and each row's own citation kept |
| `tests/test_scope_change.py` | Which PDFs a change to the manifest scope or the subfolder search would add to or remove from the index, and how the app describes that |
| `tests/test_quote_check.py` | Checking that quoted text in an answer is really in the passages read, and unquoting it when it is not |
| `tests/test_integration_tiny_pdf.py` | The integration tests above |
| `tests/test_stuck_test_guard.py` | The time limit on each test, fixtures included |
| `tests/test_pytest_config.py` | The pytest setup itself: every test has exactly one type, every module has a test file, a bare `python -m pytest` collects only `tests`, not copies of the project in worktrees, the tests use LiteLLM's own price list, and no `.env`, real key, real folder or pytest argument reaches them |
| `tests/helpers.py` | Helpers shared by several test files, such as writing an index's file list (`files.zip`) |

### Shared setup in `conftest.py`

`tests/conftest.py` applies to every test:

- It points `saved_settings.SETTINGS_PATH` and `local_llm.CONFIG_PATH` at files in a temporary folder for the whole run, so your own `saved_settings.json` and `local_llm.json` never change what the tests see, and the tests never write over them.
- It ends the whole run if any single test takes longer than 10 minutes, printing where every thread was, so a stuck test fails the pre-push hook or CI instead of holding it for hours. The limit covers each test's whole turn, including setting up the module and session fixtures the first test of a module waits for, such as the tiny-PDF index build. Set `PDF_RESEARCH_ASSISTANT_TEST_TIME_LIMIT` to a number of seconds to change the limit, or to `0` to turn it off (for example while stepping through a test in a debugger). The hooks live in `tests/stuck_test_guard.py`, which `conftest.py` loads.
- It sets a fake `OPENAI_API_KEY`, unsets `PAPER_DIR`, `INDEX_DIR` and `MANIFEST_PATH`, and sets `PYTHON_DOTENV_DISABLED` so no `.env` is loaded, in the tests or in processes they start. A test that forgot to fake a model call fails instead of spending money. A test about loading `.env` removes `PYTHON_DOTENV_DISABLED` for itself.
- It sets `LITELLM_LOCAL_MODEL_COST_MAP=True` before anything imports LiteLLM, so the tests use the price list that comes with LiteLLM instead of downloading it. That keeps the run off the network and makes collecting the tests about 15 seconds quicker. Set it to `False` first to test against the latest list.
- It gives each test a `sys.argv` with no arguments, so a command's `main()` never reads the options and file names given to pytest. A test that needs arguments sets `sys.argv` for itself.
- It provides `workspace_tmp_path`, a new empty folder under `tests/.tmp/` for one test, removed afterwards.

### The app test harness

`app.py` draws the page when it is imported, so `tests/test_app.py` imports it with a fake `streamlit` module and a fake `bootstrap` module in place (`imported_pdf_research_assistant`). Each fake widget hands back its starting value: a select box returns its first or `index` option, a number box its `value`, a text box its `value`, and so on. A test chooses other values by patching the widget it cares about.

Buttons work in two ways:

- **The click queue.** Buttons without a key prefix listed below take their answers, in the order they are drawn, from the `button_values` list a test passes in. A test that draws more of these buttons than the list holds fails with an `IndexError`, which usually means a new unkeyed button was added to the page.
- **Clicked by key.** Buttons whose key starts with `rebuild_`, `research_preset_`, `answer_search_` or `scope_` are clicked only when their key is in the test's `clicked_keys`. Buttons whose key starts with `local_llm_`, `open_chunk_`, `answer_settings_` or `index_settings_` are drawn on most pages and always stay unclicked here; their own tests draw just that part of the page with its own fake button.

So a new button should get a key with one of these prefixes, or a new prefix added to the list in `imported_pdf_research_assistant`, rather than taking a place in the click queue that other tests rely on.

The fake widgets do not keep a value between runs the way a browser does, so a bug that only shows on the second run of the page is missed here. The `AppTest` tests in `tests/test_integration_tiny_pdf.py` cover that for the sidebar.

The same harness also points `saved_settings.SETTINGS_PATH` and `research_presets.PRESETS_PATH` at files that do not exist, replaces `subprocess.run` so no question really runs, and replaces the rebuild and exhaustive-search clients so nothing is started.

### Other notes

- Exhaustive search tests make no real API calls. `tests/test_exhaustive.py` runs PaperQA's real `map_fxn_summary` with a fake summary model, so failure handling goes through the real code. They include a test that every in-scope paper appears in the results, and tests that each failure type is never reported as "no relevant evidence".
- `tests/test_saved_answers.py` writes to a real PaperQA answers index in a temporary folder. On Windows, saving to that index now and then fails with `Access is denied` while another process seems to hold one of its new files for a moment. The app tries a failed save again a few times, including a save that failed only after its answer was committed, so this should not fail a test. A test in this file that fails on a save with `Access is denied` points to a save path that is not retried, not to bad luck; run the file in a loop to catch it. Before #116 the save that finishes a committed answer had no retry; in 100 runs of `test_a_save_that_fails_after_committing_keeps_the_answer_once` it failed once. On 29 Nov 2026 a different test, `test_paperqas_own_save_cannot_save_an_empty_list_which_is_why_the_app_saves_it_itself`, failed once in a full run and then passed on its own; see #116.
- Tests known to fail now and then on Windows:
  - `tests/test_saved_answers.py` now and then, as above (#116).
  - `tests/test_rebuild_estimate.py::test_read_sample_counts_the_rest_after_the_text_so_the_next_estimate_has_every_count` used to fail about 1 run in 5, because a page count could be lost while the counts file was briefly locked (#182). Fixed in #184 on 29 Nov 2026.
  - `tests/test_rate_profiles.py::test_a_request_still_stops_waiting_when_its_time_is_up` used to fail when the machine was busy (#125). It now allows for a slow machine, and no failure has been reported since 26 Nov 2026.

  If a push is blocked by one of these alone, run that test on its own, then push again.

## Checking exhaustive search quality

Passing tests show that failures are handled and every paper is reported. They cannot show that relevance judgments are right, because a model makes those. Exhaustive search is more thorough than a normal query, but it can still misjudge relevance.

To check quality, run a real question whose answers you already know, on a small set of papers, and record which known papers were found or missed, any false positives, any failed PDFs, and the runtime and cost. This makes paid API calls, so it is not part of the automated suite.

## Where to record results

- Keep test and coverage commands in this file.
- Put actual run results in pull requests, GitHub tickets, or CI logs rather than a checked-in results file.
- Do not maintain a permanent results document in the repo, because it will go stale quickly.
