import json
import sys
from datetime import datetime
from pathlib import Path
from unittest import mock

import pytest

from pdf_research_assistant import rebuild_client
from helpers import write_files_zip

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def no_rebuild_left_over():
    """Each test starts and ends with no rebuild running and no result waiting."""
    rebuild_client._state.update(run=None, result=None)
    yield
    rebuild_client._state.update(run=None, result=None)


def _process(returncode=None):
    process = mock.Mock()
    process.poll.return_value = returncode
    return process


def _start(tmp_path, process=None, pdf_count=3):
    with mock.patch("subprocess.Popen", return_value=process or _process()) as popen:
        run = rebuild_client.start(tmp_path / "index" / "pqa_index_abc", pdf_count)
    return run, popen


def test_count_pdfs_counts_pdfs_in_the_folder_and_its_subfolders(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("a.pdf", "b.PDF", "notes.txt", "sub/c.pdf"):
        (tmp_path / name).write_bytes(b"")

    assert rebuild_client.count_pdfs(tmp_path) == 3


def test_count_pdfs_leaves_out_subfolders_when_they_are_not_searched(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("a.pdf", "b.PDF", "notes.txt", "sub/c.pdf"):
        (tmp_path / name).write_bytes(b"")

    assert rebuild_client.count_pdfs(tmp_path, recurse=False) == 2


def test_count_pdfs_is_zero_for_a_folder_that_does_not_exist(tmp_path):
    assert rebuild_client.count_pdfs(tmp_path / "missing") == 0


def test_log_path_sits_beside_the_index_folders(tmp_path):
    assert rebuild_client.log_path(tmp_path / "index" / "pqa_index_abc") == tmp_path / "index" / "rebuild.log"


def test_start_runs_the_rebuild_script_in_its_own_process_and_logs_its_output(tmp_path):
    process = _process()

    run, popen = _start(tmp_path, process)

    args, kwargs = popen.call_args
    assert args[0] == [sys.executable, "-u", str(rebuild_client.HELPER)]
    assert rebuild_client.HELPER.name == "rebuild.py"
    assert rebuild_client.HELPER.exists()
    assert Path(kwargs["stdout"].name) == tmp_path / "index" / "rebuild.log"
    assert kwargs["stdout"].closed
    assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
    assert run["process"] is process
    assert run["index_dir"] == tmp_path / "index" / "pqa_index_abc"
    assert run["log_path"] == tmp_path / "index" / "rebuild.log"
    assert run["pdf_count"] == 3
    assert run["done"] == 0
    assert rebuild_client.get_run() is run


def test_start_creates_the_index_folder_for_the_log_when_it_is_missing(tmp_path):
    _start(tmp_path)

    assert (tmp_path / "index").is_dir()


def test_start_does_not_start_a_second_rebuild_while_one_is_running(tmp_path):
    first, _ = _start(tmp_path)

    second, popen = _start(tmp_path)

    popen.assert_not_called()
    assert second is first


def test_start_forgets_the_result_of_an_earlier_rebuild(tmp_path):
    rebuild_client._state["result"] = {"ok": True}

    _start(tmp_path)

    assert rebuild_client._state["result"] is None


def test_get_run_is_none_when_no_rebuild_is_running():
    assert rebuild_client.get_run() is None


def test_note_progress_keeps_the_highest_count_seen():
    run = {"done": 0, "pdf_count": 5}

    assert rebuild_client.note_progress(run, 2) == 2
    # The index file can be unreadable for a moment while the rebuild is writing it.
    assert rebuild_client.note_progress(run, 0) == 2
    assert run["done"] == 2


def test_note_progress_never_goes_past_the_number_of_pdfs():
    assert rebuild_client.note_progress({"done": 0, "pdf_count": 5}, 9) == 5


def test_describe_progress_gives_the_count_and_the_start_time(tmp_path):
    run, _ = _start(tmp_path)
    run["started"] = run["started"].replace(hour=9, minute=5)

    assert rebuild_client.describe_progress(run, 1) == "1 of 3 PDFs done · started at 09:05"


def test_progress_fraction_is_the_share_of_pdfs_done():
    assert rebuild_client.progress_fraction({"pdf_count": 4}, 1) == 0.25


def test_progress_fraction_is_zero_when_there_are_no_pdfs():
    assert rebuild_client.progress_fraction({"pdf_count": 0}, 0) == 0.0


def test_collect_result_is_none_when_no_rebuild_is_running():
    assert rebuild_client.collect_result() is None


def test_collect_result_is_none_while_the_rebuild_is_still_running(tmp_path):
    run, _ = _start(tmp_path)

    assert rebuild_client.collect_result() is None
    assert rebuild_client.get_run() is run


def test_collect_result_ends_a_finished_rebuild_and_keeps_its_last_log_lines(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    run["log_path"].write_text("Indexed after run: 3\nFailed PDFs: 0\n", encoding="utf-8")

    result = rebuild_client.collect_result()

    assert result == {
        "ok": True,
        "stopped": False,
        "folder_missing": False,
        "no_pdfs": False,
        "folder_gone": False,
        "pdfs_gone": False,
        "skipped": [],
        "log_path": str(run["log_path"]),
        "lines": ["Indexed after run: 3", "Failed PDFs: 0"],
        "index_dir": run["index_dir"],
        "index": {"usable": True, "indexed": 0},
        "cost": None,
        "comparison": None,
        "pdf_count": 3,
        "started": run["started"],
    }
    assert rebuild_client.get_run() is None


def test_collect_result_reports_a_rebuild_that_stopped_with_an_error(tmp_path):
    _start(tmp_path, _process(returncode=1))

    assert rebuild_client.collect_result()["ok"] is False


def test_get_result_is_none_when_no_rebuild_has_ended(tmp_path):
    assert rebuild_client.get_result(tmp_path / "index" / "pqa_index_abc") is None


def test_get_result_gives_the_same_result_each_time_it_is_asked(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    result = rebuild_client.collect_result()

    assert rebuild_client.get_result(run["index_dir"]) == result
    assert rebuild_client.get_result(run["index_dir"]) == result


def test_get_result_still_gives_the_result_when_the_library_uses_another_index(tmp_path):
    _start(tmp_path, _process(returncode=0))
    result = rebuild_client.collect_result()

    # New index settings mean a new index folder beside the old one.
    assert rebuild_client.get_result(tmp_path / "index" / "pqa_index_new") == result


def test_get_result_keeps_another_librarys_result_back_until_that_library_is_in_use(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    result = rebuild_client.collect_result()

    assert rebuild_client.get_result(tmp_path / "index" / "libraries" / "Other" / "pqa_index_abc") is None
    assert rebuild_client.get_result(run["index_dir"]) == result


def test_dismiss_result_forgets_the_result_and_can_be_repeated(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    result = rebuild_client.collect_result()

    rebuild_client.dismiss_result(result)
    rebuild_client.dismiss_result(result)

    assert rebuild_client.get_result(run["index_dir"]) is None


def test_dismiss_result_leaves_the_result_of_a_later_rebuild_alone(tmp_path):
    _start(tmp_path, _process(returncode=0))
    earlier = rebuild_client.collect_result()
    run, _ = _start(tmp_path, _process(returncode=1))
    later = rebuild_client.collect_result()

    # Another browser tab still showed the earlier result.
    rebuild_client.dismiss_result(earlier | {"started": datetime(2026, 1, 2, 9, 5)})

    assert rebuild_client.get_result(run["index_dir"]) == later


def test_read_log_tail_returns_only_the_last_lines(tmp_path):
    log = tmp_path / "rebuild.log"
    log.write_text("\n".join(f"line {number}" for number in range(100)), encoding="utf-8")

    lines = rebuild_client.read_log_tail(log)

    assert len(lines) == rebuild_client.LOG_TAIL_LINES
    assert lines[-1] == "line 99"


def test_read_log_tail_is_empty_when_there_is_no_log(tmp_path):
    assert rebuild_client.read_log_tail(tmp_path / "missing.log") == []


# Stopping a rebuild


def test_stop_path_sits_beside_the_log(tmp_path):
    assert rebuild_client.stop_path(tmp_path / "index" / "pqa_index_abc") == tmp_path / "index" / "rebuild.stop"


def test_start_tells_the_rebuild_where_to_look_for_a_stop_request(tmp_path):
    _, popen = _start(tmp_path)

    env = popen.call_args.kwargs["env"]
    assert env[rebuild_client.STOP_ENV] == str(tmp_path / "index" / "rebuild.stop")
    assert rebuild_client.STOP_ENV == "PDF_RESEARCH_STOP_FILE"


def test_start_clears_a_stop_request_left_by_an_earlier_rebuild(tmp_path):
    (tmp_path / "index").mkdir()
    (tmp_path / "index" / "rebuild.stop").write_text("stop", encoding="utf-8")

    _start(tmp_path)

    assert not (tmp_path / "index" / "rebuild.stop").exists()


def test_request_stop_writes_the_stop_file_and_marks_the_run_as_stopping(tmp_path):
    run, _ = _start(tmp_path)

    rebuild_client.request_stop(run)

    assert (tmp_path / "index" / "rebuild.stop").exists()
    assert rebuild_client.is_stopping(run) is True


def test_request_stop_twice_changes_nothing(tmp_path):
    run, _ = _start(tmp_path)

    rebuild_client.request_stop(run)
    rebuild_client.request_stop(run)

    assert rebuild_client.is_stopping(run) is True


def test_a_run_is_not_stopping_until_a_stop_is_asked_for(tmp_path):
    run, _ = _start(tmp_path)

    assert rebuild_client.is_stopping(run) is False


def test_a_stop_asked_for_in_another_browser_session_shows_in_this_one(tmp_path):
    run, _ = _start(tmp_path)
    rebuild_client.request_stop(run)

    # The run is one dictionary in the server process, so every session sees the flag.
    assert rebuild_client.get_run()["stopping"] is True


def test_collect_result_reports_a_stopped_rebuild_and_clears_the_stop_file(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=rebuild_client.STOPPED_EXIT_CODE))
    rebuild_client.request_stop(run)

    result = rebuild_client.collect_result()

    assert result["stopped"] is True
    assert result["ok"] is False
    assert not (tmp_path / "index" / "rebuild.stop").exists()


def test_collect_result_does_not_call_a_rebuild_that_finished_first_stopped(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    rebuild_client.request_stop(run)

    result = rebuild_client.collect_result()

    assert result["stopped"] is False
    assert result["ok"] is True


def test_collect_result_says_whether_the_index_can_be_used_and_how_many_pdfs_it_holds(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=rebuild_client.STOPPED_EXIT_CODE))
    write_files_zip(run["index_dir"], {"a.pdf": "h1", "b.pdf": "h2", "c.pdf": "ERROR"})

    assert rebuild_client.collect_result()["index"] == {"usable": True, "indexed": 2}


def test_collect_result_says_how_many_pdfs_the_rebuild_set_out_to_index(tmp_path):
    _start(tmp_path, _process(returncode=rebuild_client.FAILED_EXIT_CODE), pdf_count=120)

    result = rebuild_client.collect_result()

    assert result["pdf_count"] == 120
    assert result["ok"] is False
    assert result["stopped"] is False


def test_read_index_state_is_an_empty_but_undamaged_index_when_nothing_was_saved_yet(tmp_path):
    assert rebuild_client.read_index_state(tmp_path / "missing") == {"usable": True, "indexed": 0}


def test_read_index_state_is_unusable_when_the_file_list_is_damaged(tmp_path):
    (tmp_path / "files.zip").write_bytes(b"half a write")

    assert rebuild_client.read_index_state(tmp_path) == {"usable": False, "indexed": 0}


def test_read_index_state_is_unusable_when_the_file_list_is_not_a_dictionary(tmp_path):
    write_files_zip(tmp_path, ["a.pdf"])

    assert rebuild_client.read_index_state(tmp_path) == {"usable": False, "indexed": 0}


def test_read_index_state_counts_only_pdfs_that_did_not_fail(tmp_path):
    write_files_zip(tmp_path, {"a.pdf": "h1", "b.pdf": rebuild_client.FAILED_DOCUMENT_ADD_ID})

    assert rebuild_client.read_index_state(tmp_path) == {"usable": True, "indexed": 1}


def test_the_failed_marker_matches_the_one_paperqa_writes():
    from paperqa.agents.search import FAILED_DOCUMENT_ADD_ID

    assert rebuild_client.FAILED_DOCUMENT_ADD_ID == FAILED_DOCUMENT_ADD_ID


# The real cost of a rebuild (#153).


def test_start_tells_the_rebuild_where_to_write_its_cost_and_clears_an_old_one(tmp_path):
    old = rebuild_client.cost_path(tmp_path / "index" / "pqa_index_abc")
    old.parent.mkdir(parents=True)
    old.write_text("{}", encoding="utf-8")

    _, popen = _start(tmp_path)

    assert popen.call_args.kwargs["env"][rebuild_client.COST_ENV] == str(tmp_path / "index" / "rebuild.cost.json")
    assert not old.exists()


def test_collect_result_reads_what_the_rebuild_cost(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    costs = {"embeddings": 0.01, "enrichment": 0.2, "citations": 0.003}
    rebuild_client.cost_path(run["index_dir"]).write_text(json.dumps(costs), encoding="utf-8")

    assert rebuild_client.collect_result()["cost"] == costs


def test_collect_result_has_no_cost_when_the_rebuild_wrote_none(tmp_path):
    _start(tmp_path, _process(returncode=1))

    assert rebuild_client.collect_result()["cost"] is None


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"embeddings": "a lot"}', '{"embeddings": 0.1}'])
def test_read_cost_is_none_for_a_cost_file_it_cannot_use(tmp_path, text):
    path = tmp_path / "rebuild.cost.json"
    path.write_text(text, encoding="utf-8")

    assert rebuild_client.read_cost(path) is None


def test_read_cost_is_none_without_a_cost_file(tmp_path):
    assert rebuild_client.read_cost(tmp_path / "missing.json") is None


def test_empty_costs_start_every_kind_at_zero():
    assert rebuild_client.empty_costs() == {"embeddings": 0.0, "enrichment": 0.0, "citations": 0.0}


def test_describe_cost_gives_the_total_then_embeddings_and_enrichment():
    assert rebuild_client.describe_cost({"embeddings": 0.0123, "enrichment": 0.5, "citations": 0.0}) == (
        "Cost worked out from LiteLLM's price list: $0.5123 in all: embeddings $0.0123, describing images and tables $0.5000."
    )


def test_describe_cost_adds_reading_citations_when_it_cost_something():
    assert rebuild_client.describe_cost({"embeddings": 0.001, "enrichment": 0.0, "citations": 0.002}) == (
        "Cost worked out from LiteLLM's price list: $0.0030 in all: embeddings $0.0010, describing images and tables $0.0000, "
        "reading citations $0.0020."
    )


# The estimate against the usage the responses reported (#172).


def _usage(calls=0, prompt=0, completion=0):
    return {"calls": calls, "prompt_tokens": prompt, "completion_tokens": completion}


def _part(tokens, cost):
    return {"tokens": tokens, "cost": cost}


def _comparison(estimate="default", **usage):
    if estimate == "default":
        estimate = {
            "pdfs": 120,
            "embeddings": _part(1_580_000, 0.0316),
            "citations": _part(0, 0.0),
            "enrichment": _part(0, 0.0),
        }
    return {"usage": {kind: usage.get(kind, _usage()) for kind in rebuild_client.COST_KINDS}, "estimate": estimate}


COSTS = {"embeddings": 0.0302, "enrichment": 0.0, "citations": 0.0}


def test_the_comparison_gives_estimate_and_reported_tokens_and_cost_for_each_part_with_the_difference():
    comparison = _comparison(embeddings=_usage(120, 1_509_134))

    lines = rebuild_client.describe_comparison(COSTS, comparison)

    assert lines[0] == rebuild_client.COMPARISON_HEADING.format(count="120 PDFs")
    assert lines[1] == (
        "Embeddings: estimated 1,580,000 tokens ($0.0316), reported 1,509,134 tokens in 120 calls ($0.0302), 5% over"
    )


def test_a_part_with_no_reported_usage_says_so_and_is_not_shown_as_zero():
    lines = rebuild_client.describe_comparison(COSTS, _comparison(embeddings=_usage(120, 1_509_134)))

    assert lines[2] == "Reading citations: estimated none, no usage reported"
    assert lines[3] == "Describing images and tables: estimated none, no usage reported"


def test_an_estimate_below_the_reported_usage_is_under():
    comparison = _comparison(citations=_usage(1, 900, 100))
    comparison["estimate"]["citations"] = _part(800, 0.0002)
    costs = COSTS | {"citations": 0.00026}

    line = rebuild_client.describe_comparison(costs, comparison)[2]

    # Prompt and reply tokens together, as the estimate counts them.
    assert line == "Reading citations: estimated 800 tokens ($0.0002), reported 1,000 tokens in 1 call ($0.0003), 20% under"


def test_an_estimate_that_matches_is_about_the_same():
    comparison = _comparison(embeddings=_usage(2, 1_580_100))

    assert rebuild_client.describe_comparison(COSTS, comparison)[1].endswith(", about the same")


def test_reported_usage_with_no_tokens_has_no_difference():
    comparison = _comparison(embeddings=_usage(1, 0))

    assert rebuild_client.describe_comparison(COSTS, comparison)[1] == (
        "Embeddings: estimated 1,580,000 tokens ($0.0316), reported 0 tokens in 1 call ($0.0302)"
    )


def test_an_estimate_whose_tokens_or_price_are_not_known_says_so():
    estimate = {
        "pdfs": 1,
        "embeddings": _part(None, None),
        "citations": _part(500, None),
        "enrichment": _part(0, 0.0),
    }
    comparison = _comparison(estimate, embeddings=_usage(1, 900), citations=_usage(1, 400, 50))

    lines = rebuild_client.describe_comparison(COSTS, comparison)

    assert lines[0] == rebuild_client.COMPARISON_HEADING.format(count="1 PDF")
    assert lines[1] == "Embeddings: estimated tokens not known, reported 900 tokens in 1 call ($0.0302)"
    assert lines[2] == "Reading citations: estimated 500 tokens (cost not known), reported 450 tokens in 1 call ($0.0000), 11% over"
    assert lines[4] == "In all: estimated cost not known, reported $0.0302"


def test_the_comparison_gives_the_total_cost_and_says_the_billed_amount_is_not_known():
    lines = rebuild_client.describe_comparison(COSTS, _comparison(embeddings=_usage(120, 1_509_134)))

    assert lines[4] == "In all: estimated $0.0316, reported $0.0302, 5% over"
    assert lines[5] == rebuild_client.BILLED_NOTE == "Billed: not known: OpenAI's responses don't include it"
    assert lines[6] == rebuild_client.PRICE_LIST_NOTE
    assert "worked out from LiteLLM's price list" in rebuild_client.PRICE_LIST_NOTE


def test_nothing_was_billed_when_only_local_models_were_used():
    free = {"pdfs": 2, "embeddings": _part(20_000, 0.0), "citations": _part(2_000, 0.0), "enrichment": _part(0, 0.0)}
    comparison = _comparison(free, embeddings=_usage(6, 28_714), citations=_usage(2, 2_245, 173))

    lines = rebuild_client.describe_comparison(rebuild_client.empty_costs(), comparison)

    assert lines[5] == rebuild_client.NOTHING_BILLED_NOTE == "Billed: nothing, as only local models were used"


@pytest.mark.parametrize("estimate", ["default", None])
def test_the_billed_amount_is_not_known_when_openai_may_have_been_called(estimate):
    # A citation read by a local model was reported, but an embedding call that OpenAI charges for may not have been.
    comparison = _comparison(estimate, citations=_usage(1, 400, 50))

    lines = rebuild_client.describe_comparison(rebuild_client.empty_costs(), comparison)

    assert rebuild_client.BILLED_NOTE in lines


def test_the_total_says_so_when_no_usage_was_reported_at_all():
    lines = rebuild_client.describe_comparison(rebuild_client.empty_costs(), _comparison())

    assert lines[4] == "In all: estimated $0.0316, no usage reported"


def test_without_an_estimate_the_comparison_gives_only_the_reported_usage():
    lines = rebuild_client.describe_comparison(COSTS, _comparison(None, embeddings=_usage(3, 900)))

    assert lines[0] == rebuild_client.NO_ESTIMATE_HEADING
    assert lines[1] == "Embeddings: reported 900 tokens in 3 calls ($0.0302)"
    assert lines[2] == "Reading citations: no usage reported"
    assert lines[4] == "In all: reported $0.0302"


def test_format_comparison_puts_each_part_on_a_line_of_its_own():
    text = rebuild_client.format_comparison(COSTS, _comparison(embeddings=_usage(120, 1_509_134)))
    lines = rebuild_client.describe_comparison(COSTS, _comparison(embeddings=_usage(120, 1_509_134)))

    assert text.splitlines() == [lines[0], *(f"- {line}" for line in lines[1:-1]), "", lines[-1]]


def test_the_cost_is_worked_out_from_litellms_price_list_and_never_called_billed():
    text = rebuild_client.describe_cost(COSTS)

    assert text.startswith("Cost worked out from LiteLLM's price list:")
    assert "billed" not in text.lower()


def test_read_comparison_reads_the_usage_and_estimate_the_rebuild_wrote(tmp_path):
    path = tmp_path / "rebuild.cost.json"
    comparison = _comparison(embeddings=_usage(1, 900))
    path.write_text(json.dumps(COSTS | comparison), encoding="utf-8")

    assert rebuild_client.read_comparison(path) == comparison
    # The costs are still read as before.
    assert rebuild_client.read_cost(path) == COSTS


@pytest.mark.parametrize(
    "record",
    [
        "not json",
        json.dumps(COSTS),
        json.dumps(COSTS | {"usage": "lots", "estimate": None}),
        json.dumps(COSTS | {"usage": {"embeddings": _usage()}, "estimate": None}),
        json.dumps(COSTS | {"usage": {kind: _usage(calls="1") for kind in ("embeddings", "enrichment", "citations")}}),
    ],
)
def test_read_comparison_is_none_for_a_record_without_usable_usage(tmp_path, record):
    path = tmp_path / "rebuild.cost.json"
    path.write_text(record, encoding="utf-8")

    assert rebuild_client.read_comparison(path) is None


def test_read_comparison_is_none_without_a_cost_file(tmp_path):
    assert rebuild_client.read_comparison(tmp_path / "missing.json") is None


def test_collect_result_reads_the_comparison(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    comparison = _comparison(embeddings=_usage(1, 900))
    rebuild_client.cost_path(run["index_dir"]).write_text(json.dumps(COSTS | comparison), encoding="utf-8")

    assert rebuild_client.collect_result()["comparison"] == comparison


# A PDF folder that does not exist or cannot be reached (#188).


def test_describe_missing_folder_is_none_for_a_folder_that_is_there(tmp_path):
    assert rebuild_client.describe_missing_folder(tmp_path) is None


def test_describe_missing_folder_names_a_folder_that_is_not_there(tmp_path):
    message = rebuild_client.describe_missing_folder(tmp_path / "nowhere")

    assert message.startswith(f"The PDF folder “{tmp_path / 'nowhere'}” doesn't exist or can't be reached")


def test_describe_missing_folder_says_what_the_missing_folder_stops(tmp_path):
    message = rebuild_client.describe_missing_folder(tmp_path / "nowhere", "nothing was saved")

    assert "doesn't exist or can't be reached, so nothing was saved. Reconnect the drive" in message


def test_describe_missing_folder_says_the_index_cannot_be_rebuilt_unless_told_otherwise(tmp_path):
    message = rebuild_client.describe_missing_folder(tmp_path / "nowhere")

    assert "so the index can't be rebuilt. Reconnect the drive" in message


def test_describe_missing_folder_names_a_path_that_is_a_file(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF")

    assert str(tmp_path / "a.pdf") in rebuild_client.describe_missing_folder(tmp_path / "a.pdf")


@pytest.mark.parametrize("returncode, missing", [(5, True), (4, False), (1, False), (0, False)])
def test_collect_result_says_whether_the_pdf_folder_was_missing(tmp_path, returncode, missing):
    _start(tmp_path, _process(returncode=returncode))

    result = rebuild_client.collect_result()

    assert result["folder_missing"] is missing
    assert result["ok"] is (returncode == 0)
    assert result["stopped"] is False


def test_each_exit_code_has_one_meaning():
    codes = [
        rebuild_client.STOPPED_EXIT_CODE,
        rebuild_client.FAILED_EXIT_CODE,
        rebuild_client.NO_FOLDER_EXIT_CODE,
        rebuild_client.NO_PDFS_EXIT_CODE,
        rebuild_client.FOLDER_GONE_EXIT_CODE,
        rebuild_client.PDFS_GONE_EXIT_CODE,
    ]

    # 0 is success, 1 a crash and 2 an unknown library.
    assert len({0, 1, 2, *codes}) == 9


# A PDF folder that holds no PDF a rebuild would index (#212).


@pytest.mark.parametrize(
    "listed, start",
    [
        (1, "The only PDF in the paper list is not in the PDF folder “papers”, so the index can't be rebuilt."),
        (3, "None of the 3 PDFs in the paper list is in the PDF folder “papers”, so the index can't be rebuilt."),
    ],
)
def test_describe_no_pdfs_says_the_listed_pdfs_are_not_in_the_folder(listed, start):
    message = rebuild_client.describe_no_pdfs(Path("papers"), listed, recurse=True)

    assert message == f"{start} {rebuild_client.MISSING_LISTED_FIX}"


def test_describe_no_pdfs_says_an_unlisted_folder_is_empty():
    message = rebuild_client.describe_no_pdfs(Path("papers"), 0, recurse=True)

    assert message.startswith("There are no PDFs in the PDF folder “papers” or its subfolders, so the index can't")
    assert "Search subfolders" not in message


def test_describe_no_pdfs_says_when_subfolders_were_not_searched():
    message = rebuild_client.describe_no_pdfs(Path("papers"), 0, recurse=False)

    assert message.startswith("There are no PDFs in the PDF folder “papers”, so the index can't be rebuilt.")
    assert "**" not in message
    assert "turn on Search subfolders" in message


@pytest.mark.parametrize("returncode, no_pdfs", [(6, True), (5, False), (4, False), (1, False), (0, False)])
def test_collect_result_says_whether_there_were_no_pdfs_to_index(tmp_path, returncode, no_pdfs):
    _start(tmp_path, _process(returncode=returncode))

    result = rebuild_client.collect_result()

    assert result["no_pdfs"] is no_pdfs
    assert result["ok"] is (returncode == 0)
    assert result["folder_missing"] is (returncode == 5)


# PDFs or the PDF folder disappearing while a rebuild runs (#214).


@pytest.mark.parametrize("returncode, key", [(7, "folder_gone"), (8, "pdfs_gone"), (5, None), (4, None), (0, None)])
def test_collect_result_says_what_disappeared_while_the_rebuild_ran(tmp_path, returncode, key):
    _start(tmp_path, _process(returncode=returncode))

    result = rebuild_client.collect_result()

    assert [name for name in ("folder_gone", "pdfs_gone") if result[name]] == ([key] if key else [])


def test_start_tells_the_rebuild_where_to_name_skipped_pdfs_and_clears_an_old_list(tmp_path):
    old = rebuild_client.skipped_path(tmp_path / "index" / "pqa_index_abc")
    old.parent.mkdir(parents=True)
    old.write_text('["old.pdf"]', encoding="utf-8")

    _, popen = _start(tmp_path)

    assert popen.call_args.kwargs["env"][rebuild_client.SKIPPED_ENV] == str(tmp_path / "index" / "rebuild.skipped.json")
    assert not old.exists()


def test_collect_result_names_the_skipped_pdfs(tmp_path):
    run, _ = _start(tmp_path, _process(returncode=0))
    rebuild_client.skipped_path(run["index_dir"]).write_text('["a.pdf", "sub/b.pdf"]', encoding="utf-8")

    assert rebuild_client.collect_result()["skipped"] == ["a.pdf", "sub/b.pdf"]


@pytest.mark.parametrize("text", [None, "", '["a.pdf"', '{"a": 1}', "[1]"])
def test_read_skipped_is_empty_for_a_list_it_cannot_use(tmp_path, text):
    if text is not None:
        (tmp_path / "list.json").write_text(text, encoding="utf-8")

    assert rebuild_client.read_skipped(tmp_path / "list.json") == []


def test_describe_skipped_counts_the_pdfs():
    assert rebuild_client.describe_skipped(1) == (
        "1 PDF was skipped, because it was no longer in the PDF folder when the rebuild came to it:"
    )
    assert rebuild_client.describe_skipped(2).startswith("2 PDFs were skipped, because they were no longer in")


def test_describe_folder_gone_names_the_folder_and_counts_the_pdfs_left():
    message = rebuild_client.describe_folder_gone(Path("papers"), 1)

    assert message.startswith("The PDF folder “papers” disappeared while the rebuild was running, so it stopped.")
    assert "1 PDF is not indexed yet." in message
    assert "3 PDFs are not indexed yet." in rebuild_client.describe_folder_gone(Path("papers"), 3)


def test_describe_pdfs_gone_counts_the_pdfs_and_says_how_to_remove_them():
    assert rebuild_client.describe_pdfs_gone(1).startswith("1 PDF disappeared from the PDF folder as the")
    message = rebuild_client.describe_pdfs_gone(2)
    assert message.startswith("2 PDFs disappeared from the PDF folder as the")
    assert "before removing anything from the index" in message
    assert "rebuild again" in message


def test_use_local_price_list_has_litellm_use_its_own_copy_of_its_price_list_when_nothing_says_otherwise():
    environ = {}

    rebuild_client.use_local_price_list(environ)

    assert environ == {rebuild_client.LOCAL_PRICE_LIST_ENV: "True"}


def test_use_local_price_list_keeps_a_choice_already_made():
    environ = {rebuild_client.LOCAL_PRICE_LIST_ENV: "False"}

    rebuild_client.use_local_price_list(environ)

    assert environ == {rebuild_client.LOCAL_PRICE_LIST_ENV: "False"}
