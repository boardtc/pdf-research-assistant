# Tests

The test suite for PDF Research Assistant. No test calls OpenAI or any other paid API.

Run it from the project root:

```powershell
python -m pip install -e .[dev]
python -m pytest
```

Each module in `src/pdf_research_assistant` has a test file of the same name here, `test_<module>.py`. `conftest.py` and `stuck_test_guard.py` hold the setup shared by every test, and `fixtures/` holds the one-page PDF the integration tests index.

[TESTING.md](../TESTING.md) has the rest: what each test file covers, how to run one file or check coverage, the pre-push hook and CI, and the tests known to fail now and then.
