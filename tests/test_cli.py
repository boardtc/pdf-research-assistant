import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def query_papers_module():
    sys.modules.pop("pdf_research_assistant.cli", None)
    module = importlib.import_module("pdf_research_assistant.cli")
    # Never start a real query process; the tests that check the spare process look at this mock.
    # The library tests below choose a library; these tests skip that step.
    with mock.patch.object(module.query_client, "prepare"), mock.patch.object(module, "choose_library", return_value=None):
        yield module
    sys.modules.pop("pdf_research_assistant.cli", None)


def test_main_returns_zero_when_user_quits_immediately(query_papers_module):
    # Mock input so the CLI loop follows the immediate-exit branch.
    with mock.patch("builtins.input", return_value="quit"):
        exit_code = query_papers_module.main()

    assert exit_code == 0


def test_main_prints_subprocess_error_message_when_helper_fails_without_stdout(query_papers_module):
    result = SimpleNamespace(returncode=1, stdout="   ", stderr="helper failed")

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can drive the non-zero-returncode branch without spawning a helper.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert on the CLI error output.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nQuery failed."),
        mock.call("helper failed"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_prints_generic_failure_only_when_helper_fails_without_stdout_or_stderr(query_papers_module):
    result = SimpleNamespace(returncode=1, stdout="   ", stderr="   ")

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can drive the empty-error-output branch.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert that only the generic failure line is shown.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [mock.call("\nQuery failed."), mock.call("\nQuestions asked this session: 1. Total cost: $0.0000")]


def test_main_prints_stderr_when_stdout_is_not_json_and_stderr_is_present(query_papers_module):
    result = SimpleNamespace(returncode=0, stdout="not json", stderr="better error")

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can reach the JSON decode error branch.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert that stderr takes precedence after decode failure.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nQuery failed."),
        mock.call("better error"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_prints_stdout_when_stdout_is_not_json_and_stderr_is_empty(query_papers_module):
    result = SimpleNamespace(returncode=0, stdout="plain text failure", stderr="   ")

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can reach the stdout-fallback branch after decode failure.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert on the displayed fallback output.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nQuery failed."),
        mock.call("plain text failure"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_prints_generic_failure_when_stdout_is_empty_json_decode_fails_and_stderr_is_empty(query_papers_module):
    result = SimpleNamespace(returncode=0, stdout="", stderr="   ")

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can reach the decode-error branch with no fallback message text.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert that only the generic failure line is shown.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [mock.call("\nQuery failed."), mock.call("\nQuestions asked this session: 1. Total cost: $0.0000")]


def test_main_prints_answer_when_payload_is_successful(query_papers_module):
    result = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({"ok": True, "answer": "Answer text"}),
        stderr="",
    )

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can drive the successful payload branch.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert on the displayed answer.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nAnswer text"),
        mock.call("Cost: $0.0000"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_says_when_an_answer_could_not_be_kept_for_searching(query_papers_module):
    result = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({"ok": True, "answer": "Answer text", "save_error": "OSError: disk full"}),
        stderr="",
    )

    with mock.patch("builtins.input", side_effect=["question", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=result), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    assert print_mock.call_args_list == [
        mock.call("\nAnswer text"),
        mock.call("Cost: $0.0000"),
        mock.call(f"\n{query_papers_module.ANSWER_NOT_SAVED_NOTE} OSError: disk full"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_prints_answer_when_nonzero_returncode_still_includes_successful_json_payload(query_papers_module):
    result = SimpleNamespace(
        returncode=1,
        stdout=json.dumps({"ok": True, "answer": "Recovered answer"}),
        stderr="helper complained",
    )

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can show that stdout payload wins when it is present and valid JSON.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert on the displayed recovered answer.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nRecovered answer"),
        mock.call("Cost: $0.0000"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_prints_payload_error_type_and_message_when_payload_is_not_ok(query_papers_module):
    result = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({"ok": False, "error_type": "ValueError", "error": "bad payload"}),
        stderr="",
    )

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can drive the application-level error branch.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert on the rendered error summary.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nValueError: bad payload"),
        mock.call("Cost: $0.0000"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def test_main_defaults_error_type_and_message_when_error_payload_fields_are_missing(query_papers_module):
    result = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({"ok": False}),
        stderr="",
    )

    # Mock input so the loop processes one question and then exits cleanly.
    with mock.patch("builtins.input", side_effect=["question", "quit"]):
        # Mock the query client so the test can drive the fallback error formatting branch.
        with mock.patch.object(query_papers_module.query_client, "run", return_value=result):
            # Mock print so the test can assert on the default error summary.
            with mock.patch("builtins.print") as print_mock:
                exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list == [
        mock.call("\nError: Unknown error"),
        mock.call("Cost: $0.0000"),
        mock.call("\nQuestions asked this session: 1. Total cost: $0.0000"),
    ]


def _ok_result(answer, cost):
    return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "answer": answer, "cost": cost}), stderr="")


def test_main_prints_each_answers_cost_on_its_own_line(query_papers_module):
    with mock.patch("builtins.input", side_effect=["question", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=_ok_result("Answer text", 0.0012)), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    assert print_mock.call_args_list[:2] == [mock.call("\nAnswer text"), mock.call("Cost: $0.0012")]


def test_main_says_when_an_answers_cost_would_round_to_zero(query_papers_module):
    with mock.patch("builtins.input", side_effect=["question", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=_ok_result("Answer text", 0.00000018)), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    assert mock.call("Cost: less than $0.0001") in print_mock.call_args_list


def test_main_prints_the_question_count_and_total_cost_on_quit(query_papers_module):
    results = [_ok_result("First", 0.0012), _ok_result("Second", 0.0030)]

    with mock.patch("builtins.input", side_effect=["one", "two", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", side_effect=results), \
            mock.patch("builtins.print") as print_mock:
        exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list[-1] == mock.call("\nQuestions asked this session: 2. Total cost: $0.0042")


def test_main_prints_a_failed_questions_cost_and_adds_it_to_the_session_total(query_papers_module):
    failed = SimpleNamespace(
        returncode=0, stdout=json.dumps({"ok": False, "error_type": "TimeoutError", "error": "boom", "cost": 0.0008}), stderr=""
    )

    with mock.patch("builtins.input", side_effect=["one", "two", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", side_effect=[_ok_result("First", 0.0012), failed]), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    assert print_mock.call_args_list[-3:] == [
        mock.call("\nTimeoutError: boom"),
        mock.call("Cost: $0.0008"),
        mock.call("\nQuestions asked this session: 2. Total cost: $0.0020"),
    ]


NO_INDEX = SimpleNamespace(
    returncode=0,
    stdout=json.dumps(
        {"ok": False, "error_type": "RuntimeError", "error": "Index pqa_index_1 was empty, please rebuild it.", "cost": 0.0}
    ),
    stderr="",
)


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["pdf-research"], "pdf-research-rebuild"),
        (["pdf-research", "--library", "Module 2"], 'pdf-research-rebuild --library "Module 2"'),
    ],
)
def test_main_says_how_to_build_the_index_when_there_is_none_and_counts_no_question(query_papers_module, argv, command):
    with mock.patch.object(sys, "argv", argv), \
            mock.patch("builtins.input", side_effect=["question", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=NO_INDEX), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    # No error, no cost line and no session total.
    assert print_mock.call_args_list == [
        mock.call(f"\nThere is no index for these settings yet. Build it with {command}, then ask again.")
    ]


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        (["pdf-research"], "pdf-research-rebuild"),
        (["pdf-research", "--library", "Module 2"], 'pdf-research-rebuild --library "Module 2"'),
    ],
)
def test_main_says_when_every_pdf_failed_to_index_and_counts_no_question(query_papers_module, argv, command):
    reply = {"ok": False, "error_type": "EveryPdfFailedError", "error": "All 3 PDFs failed.", "cost": 0.0}
    result = SimpleNamespace(returncode=0, stdout=json.dumps(reply), stderr="")

    with mock.patch.object(sys, "argv", argv), \
            mock.patch("builtins.input", side_effect=["question", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=result), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    assert print_mock.call_args_list == [
        mock.call(f"\nAll 3 PDFs failed. To try again and see which PDFs fail, run {command}.")
    ]


def test_main_still_counts_the_questions_answered_before_one_with_no_index(query_papers_module):
    with mock.patch("builtins.input", side_effect=["one", "two", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", side_effect=[_ok_result("First", 0.0012), NO_INDEX]), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    assert print_mock.call_args_list[-1] == mock.call("\nQuestions asked this session: 1. Total cost: $0.0012")


def test_main_prints_no_session_total_when_no_question_was_asked(query_papers_module):
    with mock.patch("builtins.input", return_value="quit"), \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    print_mock.assert_not_called()


def _plan(**overrides):
    values = {
        "paper_count": 2,
        "status_counts": {"loadable": 2},
        "chunk_count": 5,
        "cost_usd": {"low": 0.01, "typical": 0.02, "high": 0.03},
        "estimated_minutes": 1.0,
    }
    return values | overrides


def _printed(print_mock):
    return "\n".join(str(call.args[0]) if call.args else "" for call in print_mock.call_args_list)


def _run_exhaustive_cli(module, inputs, plan=None, summary=None, plan_error=None, poll_values=(0,), finished=(2,)):
    client = module.exhaustive_client
    process = mock.Mock()
    process.poll.side_effect = list(poll_values)
    plan_mock = mock.Mock(side_effect=plan_error) if plan_error else mock.Mock(return_value=plan or _plan())
    with mock.patch.object(sys, "argv", ["pdf-research", "--exhaustive"]), \
            mock.patch("builtins.input", side_effect=inputs), \
            mock.patch.object(client, "request_plan", plan_mock), \
            mock.patch.object(client, "new_run_dir", return_value=Path("run-dir")), \
            mock.patch.object(client, "start_run", return_value=process) as start_run, \
            mock.patch.object(client, "count_finished_papers", side_effect=list(finished)), \
            mock.patch.object(client, "read_summary", return_value=summary), \
            mock.patch.object(client, "describe_crash", return_value="It crashed."), \
            mock.patch.object(module.query_client, "run") as query_run, \
            mock.patch.object(module.time, "sleep"), \
            mock.patch("builtins.print") as print_mock:
        exit_code = module.main()
    return SimpleNamespace(exit_code=exit_code, start_run=start_run, query_run=query_run, output=_printed(print_mock))


def _finished_summary():
    return {
        "paper_count": 2,
        "status_counts": {"relevant": 1},
        "failed_chunks": 0,
        "cost_usd": 0.5,
        "cost_may_be_understated": False,
        "runtime_seconds": 60,
        "stopped_early": False,
        "stop_reason": None,
    }


def test_main_uses_normal_query_mode_by_default(query_papers_module):
    result = SimpleNamespace(returncode=0, stdout='{"ok": true, "answer": "Answer"}', stderr="")

    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch("builtins.input", side_effect=["question", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=result) as run, \
            mock.patch.object(query_papers_module.exhaustive_client, "request_plan") as request_plan, \
            mock.patch("builtins.print"):
        query_papers_module.main()

    run.assert_called_once_with("question")
    request_plan.assert_not_called()


def test_exhaustive_shows_the_plan_before_asking_to_confirm(query_papers_module):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", "no", "quit"])

    assert "Papers in scope: 2" in outcome.output
    assert "Estimated cost: $0.01 to $0.03, typically $0.02" in outcome.output


@pytest.mark.parametrize("local, prompt", [(False, "this paid search"), (True, "this search")])
def test_exhaustive_calls_the_search_paid_only_when_openai_answers(query_papers_module, local, prompt):
    with mock.patch.object(query_papers_module.exhaustive_client, "request_plan", return_value=_plan() | {"local": local}), \
            mock.patch("builtins.input", return_value="no") as ask, \
            mock.patch("builtins.print"):
        query_papers_module.run_exhaustive_question("q")

    ask.assert_called_once_with(f"\nType yes to run {prompt}: ")


@pytest.mark.parametrize("answer", ["no", "", "y", "maybe"])
def test_exhaustive_makes_no_run_unless_the_user_types_yes(query_papers_module, answer):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", answer, "quit"])

    outcome.start_run.assert_not_called()
    assert "No API calls were made" in outcome.output


def test_exhaustive_runs_after_yes_and_reports_actual_cost(query_papers_module):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", "YES", "quit"], summary=_finished_summary())

    outcome.start_run.assert_called_once_with("q", Path("run-dir"))
    outcome.query_run.assert_not_called()
    assert "Actual cost: $0.5000" in outcome.output
    assert f"Report: {Path('run-dir') / 'report.md'}" in outcome.output
    assert "`" not in outcome.output
    assert outcome.exit_code == 0


def test_exhaustive_shows_progress_only_when_it_changes(query_papers_module):
    outcome = _run_exhaustive_cli(
        query_papers_module,
        ["q", "yes", "quit"],
        summary=_finished_summary(),
        poll_values=(None, None, None, 0),
        finished=(0, 1, 1),
    )

    assert outcome.output.count("1 of 2 papers finished") == 1
    assert outcome.output.count("0 of 2 papers finished") == 1


def test_exhaustive_refuses_to_run_when_no_paper_can_be_searched(query_papers_module):
    plan = _plan(status_counts={"not_indexed": 2}, chunk_count=0)

    outcome = _run_exhaustive_cli(query_papers_module, ["q", "quit"], plan=plan)

    outcome.start_run.assert_not_called()
    assert "pdf-research-rebuild" in outcome.output


def test_exhaustive_reports_a_planning_failure_and_keeps_going(query_papers_module):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", "quit"], plan_error=RuntimeError("bad index"))

    outcome.start_run.assert_not_called()
    assert "bad index" in outcome.output
    assert outcome.exit_code == 0


def test_exhaustive_says_so_when_the_run_crashes(query_papers_module):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", "yes", "quit"], summary=None)

    assert "It crashed." in outcome.output


def test_exhaustive_prints_no_session_total_on_quit(query_papers_module):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", "YES", "quit"], summary=_finished_summary())

    assert "this session" not in outcome.output


# What the byte order mark at the start of piped input becomes when it is read as UTF-8, and as Windows' cp1252.
MARKS = ["﻿", "ï»¿"]
EMPTY_LINES = ["", "   ", "\t", *MARKS, MARKS[0] + "  ", "  " + MARKS[1]]


@pytest.mark.parametrize("line", EMPTY_LINES)
def test_main_ignores_an_empty_line_and_asks_again(query_papers_module, line):
    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch("builtins.input", side_effect=[line, line, "quit"]) as ask, \
            mock.patch.object(query_papers_module.query_client, "run") as run, \
            mock.patch("builtins.print") as print_mock:
        exit_code = query_papers_module.main()

    assert exit_code == 0
    assert ask.call_count == 3
    run.assert_not_called()
    # No "Questions asked this session" line either: an empty line isn't counted.
    print_mock.assert_not_called()


def test_main_counts_only_the_real_question_among_empty_lines(query_papers_module):
    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch("builtins.input", side_effect=["", "question", " ", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=_ok_result("Answer text", 0.0012)) as run, \
            mock.patch("builtins.print") as print_mock:
        query_papers_module.main()

    run.assert_called_once_with("question")
    assert print_mock.call_args_list[-1] == mock.call("\nQuestions asked this session: 1. Total cost: $0.0012")


@pytest.mark.parametrize("line", EMPTY_LINES)
def test_exhaustive_ignores_an_empty_line_and_asks_again(query_papers_module, line):
    module = query_papers_module
    with mock.patch.object(sys, "argv", ["pdf-research", "--exhaustive"]), \
            mock.patch("builtins.input", side_effect=[line, line, "quit"]) as ask, \
            mock.patch.object(module.exhaustive_client, "request_plan", side_effect=RuntimeError("planned")) as request_plan, \
            mock.patch("builtins.print") as print_mock:
        exit_code = module.main()

    assert exit_code == 0
    assert ask.call_count == 3
    request_plan.assert_not_called()
    print_mock.assert_not_called()


# The input ends without "quit": piped questions, or Ctrl+Z or Ctrl+D at the prompt (#252).


@pytest.mark.parametrize("argv", [["pdf-research"], ["pdf-research", "--exhaustive"]])
@pytest.mark.parametrize("lines", [[], [""]])
def test_the_end_of_the_input_stops_the_command_as_quit_does(query_papers_module, argv, lines):
    module = query_papers_module
    with mock.patch.object(sys, "argv", argv), \
            mock.patch("builtins.input", side_effect=[*lines, EOFError]), \
            mock.patch.object(module.query_client, "run") as run, \
            mock.patch.object(module.exhaustive_client, "request_plan") as request_plan, \
            mock.patch("builtins.print") as print_mock:
        exit_code = module.main()

    assert exit_code == 0
    run.assert_not_called()
    request_plan.assert_not_called()
    # Only the end of the prompt's own line: no question was asked, so there is no total.
    assert print_mock.call_args_list == [mock.call()]


def test_the_end_of_the_input_prints_the_question_count_and_total_cost(query_papers_module):
    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch("builtins.input", side_effect=["question", EOFError]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=_ok_result("Answer text", 0.0012)), \
            mock.patch("builtins.print") as print_mock:
        exit_code = query_papers_module.main()

    assert exit_code == 0
    assert print_mock.call_args_list[-1] == mock.call("\nQuestions asked this session: 1. Total cost: $0.0012")


def test_the_end_of_the_input_at_the_exhaustive_prompt_is_not_a_yes(query_papers_module):
    outcome = _run_exhaustive_cli(query_papers_module, ["q", EOFError, EOFError])

    outcome.start_run.assert_not_called()
    assert "Cancelled. No API calls were made." in outcome.output
    assert outcome.exit_code == 0


@pytest.mark.parametrize("mark", MARKS)
@pytest.mark.parametrize("argv", [["pdf-research"], ["pdf-research", "--exhaustive"]])
def test_quit_works_after_a_byte_order_mark(query_papers_module, mark, argv):
    module = query_papers_module
    with mock.patch.object(sys, "argv", argv), \
            mock.patch("builtins.input", side_effect=[mark + "quit"]), \
            mock.patch.object(module.query_client, "run") as run, \
            mock.patch.object(module.exhaustive_client, "request_plan") as request_plan:
        exit_code = module.main()

    assert exit_code == 0
    run.assert_not_called()
    request_plan.assert_not_called()


@pytest.mark.parametrize("mark", MARKS)
def test_a_question_is_sent_without_the_byte_order_mark_in_front_of_it(query_papers_module, mark):
    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch("builtins.input", side_effect=[mark + " What is résumé? ", "quit"]), \
            mock.patch.object(query_papers_module.query_client, "run", return_value=_ok_result("Answer text", 0.0)) as run, \
            mock.patch("builtins.print"):
        query_papers_module.main()

    run.assert_called_once_with("What is résumé?")


def test_empty_lines_start_no_extra_query_processes():
    sys.modules.pop("pdf_research_assistant.cli", None)
    module = importlib.import_module("pdf_research_assistant.cli")
    waiting = mock.Mock()
    waiting.poll.return_value = None
    # The real prepare runs here; only the process it would start is faked.
    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch.object(module, "choose_library", return_value=None), \
            mock.patch.object(module.query_client, "_spare", None), \
            mock.patch.object(module.query_client, "start_process", return_value=waiting) as start_process, \
            mock.patch.object(module.query_client, "run") as run, \
            mock.patch("builtins.input", side_effect=["", "", "", "quit"]):
        module.main()
    sys.modules.pop("pdf_research_assistant.cli", None)

    run.assert_not_called()
    start_process.assert_called_once_with()


def test_main_keeps_a_spare_query_process_ready_while_the_user_types_each_question(query_papers_module):
    result = SimpleNamespace(returncode=0, stdout='{"ok": true, "answer": "Answer"}', stderr="")
    calls = []
    module = query_papers_module

    with mock.patch.object(sys, "argv", ["pdf-research"]), \
            mock.patch("builtins.input", side_effect=lambda _prompt: calls.append("input") or ["q1", "q2", "quit"][calls.count("input") - 1]), \
            mock.patch.object(module.query_client, "prepare", side_effect=lambda: calls.append("prepare")), \
            mock.patch.object(module.query_client, "run", side_effect=lambda _q: calls.append("run") or result), \
            mock.patch("builtins.print"):
        module.main()

    assert calls == ["prepare", "input", "run", "prepare", "input", "run", "prepare", "input"]


def test_exhaustive_mode_starts_no_spare_query_process(query_papers_module):
    module = query_papers_module

    with mock.patch.object(sys, "argv", ["pdf-research", "--exhaustive"]), \
            mock.patch("builtins.input", return_value="quit"), \
            mock.patch.object(module.query_client, "prepare") as prepare:
        module.main()

    prepare.assert_not_called()


@pytest.fixture
def cli_with_libraries(tmp_path):
    """The CLI with two libraries, Course A (from the environment, last chosen in the app) and Course B."""
    import dotenv

    from pdf_research_assistant import libraries

    first = tmp_path / "Course A"
    first.mkdir()
    (tmp_path / "Course B").mkdir()
    env = {"PAPER_DIR": str(first), "INDEX_DIR": str(tmp_path / "index"), "MANIFEST_PATH": str(tmp_path / "list.csv")}
    with mock.patch.dict("os.environ", env), mock.patch.object(dotenv, "load_dotenv"), \
            mock.patch.object(libraries, "LIBRARIES_PATH", tmp_path / "libraries.json"):
        os.environ.pop(libraries.CHOSEN_ENV, None)
        first_library = libraries.from_env()
        libraries.add("Course B", str(tmp_path / "Course B"), "", first_library, tmp_path / "index")
        libraries.switch("Course A", first_library)
        sys.modules.pop("pdf_research_assistant.cli", None)
        module = importlib.import_module("pdf_research_assistant.cli")
        with mock.patch.object(module.query_client, "prepare") as prepare:
            yield SimpleNamespace(module=module, prepare=prepare, libraries=libraries)
        sys.modules.pop("pdf_research_assistant.cli", None)


def _run_cli(cli, argv, inputs=("quit",)):
    with mock.patch.object(sys, "argv", ["pdf-research", *argv]), \
            mock.patch("builtins.input", side_effect=list(inputs)), \
            mock.patch("builtins.print") as print_mock:
        exit_code = cli.module.main()
    return exit_code, [str(call.args[0]) if call.args else "" for call in print_mock.call_args_list]


def test_library_flag_makes_questions_use_that_library_and_says_so_first(cli_with_libraries):
    exit_code, printed = _run_cli(cli_with_libraries, ["--library", "course b"])

    assert exit_code == 0
    assert printed[0] == "Library: Course B"
    # The query processes started from here read the library from this variable, not from libraries.json.
    assert os.environ[cli_with_libraries.libraries.CHOSEN_ENV] == "Course B"
    cli_with_libraries.prepare.assert_called_once()
    assert cli_with_libraries.libraries.load(cli_with_libraries.libraries.from_env())[1] == "Course A"


def test_library_flag_makes_an_exhaustive_plan_use_that_library(cli_with_libraries):
    chosen = []
    client = cli_with_libraries.module.exhaustive_client

    def plan(question):
        chosen.append(os.environ.get(cli_with_libraries.libraries.CHOSEN_ENV))
        raise RuntimeError("stop here")

    with mock.patch.object(client, "request_plan", side_effect=plan):
        exit_code, printed = _run_cli(cli_with_libraries, ["--exhaustive", "--library", "Course B"], ["q", "quit"])

    assert exit_code == 0
    assert printed[0] == "Library: Course B"
    assert chosen == ["Course B"]


def test_without_the_flag_the_library_last_chosen_in_the_app_is_used(cli_with_libraries):
    exit_code, printed = _run_cli(cli_with_libraries, [])

    assert exit_code == 0
    assert printed[0] == "Library: Course A"
    assert cli_with_libraries.libraries.CHOSEN_ENV not in os.environ


def test_an_unknown_library_lists_the_libraries_and_exits_with_an_error(cli_with_libraries):
    exit_code, printed = _run_cli(cli_with_libraries, ["--library", "Course C"])

    assert exit_code == 2
    assert printed == ["There is no library called “Course C”.", "Libraries:\n- Course A (last chosen in the app)\n- Course B"]
    cli_with_libraries.prepare.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["--libary", "Course B"], "--libary Course B"),
        (["--exhuastive"], "--exhuastive"),
        (["--list-libraries", "--estimate"], "--estimate"),
        (["What is feedback?"], "What is feedback?"),
    ],
)
def test_an_argument_it_does_not_know_stops_it_before_a_question(cli_with_libraries, capsys, argv, named):
    """#227: a mistyped option was ignored, so a paid question could go to the wrong library."""
    with mock.patch.object(sys, "argv", ["pdf-research", *argv]), mock.patch("builtins.input") as input_mock:
        with pytest.raises(SystemExit) as stopped:
            cli_with_libraries.module.main()

    assert stopped.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.startswith("usage: pdf-research")
    assert f"unrecognized arguments: {named}" in output.err
    input_mock.assert_not_called()
    cli_with_libraries.prepare.assert_not_called()


def test_list_libraries_prints_the_list_and_asks_nothing(cli_with_libraries):
    exit_code, printed = _run_cli(cli_with_libraries, ["--list-libraries"], inputs=())

    assert exit_code == 0
    assert printed == ["Libraries:\n- Course A (last chosen in the app)\n- Course B"]
    cli_with_libraries.prepare.assert_not_called()
