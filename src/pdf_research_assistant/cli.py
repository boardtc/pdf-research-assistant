import argparse
import json
import os
import sys
import time

from pdf_research_assistant import exhaustive_client, libraries, query_client
from pdf_research_assistant.costs import format_cost

PROGRESS_POLL_SECONDS = 2
ANSWER_NOT_SAVED_NOTE = "This answer could not be kept for searching later:"
# Windows PowerShell can put a byte order mark in front of piped input. Python reads it as one character when
# the input is UTF-8, and as three when it is cp1252, the usual encoding of piped input on Windows.
BYTE_ORDER_MARKS = ("\ufeff", "\u00ef\u00bb\u00bf")


def read_line(prompt: str, at_end: str) -> str:
    """Ask for a line of input, or return at_end when the input has ended, as piped input does."""
    try:
        return input(prompt)
    except EOFError:
        # Nothing was typed, so the prompt's own line is still open.
        print()
        return at_end


def run_exhaustive_question(question: str) -> None:
    """Show the plan, get confirmation, then follow a paid run to the end."""
    try:
        plan = exhaustive_client.request_plan(question)
    except RuntimeError as exc:
        print(f"\nCould not plan the search: {exc}")
        return
    print()
    for line in exhaustive_client.describe_plan(plan):
        print(line)
    if not exhaustive_client.can_run(plan):
        print(exhaustive_client.NOTHING_TO_SEARCH_MESSAGE)
        return
    prompt = f"\nType yes to run this {'' if plan.get('local') else 'paid '}search: "
    if read_line(prompt, at_end="no").strip().lower() != "yes":
        print("Cancelled. No API calls were made.")
        return

    output_dir = exhaustive_client.new_run_dir()
    process = exhaustive_client.start_run(question, output_dir)
    shown = None
    while process.poll() is None:
        finished = exhaustive_client.count_finished_papers(output_dir)
        if finished != shown:
            print(f"{finished} of {plan['paper_count']} papers finished")
            shown = finished
        time.sleep(PROGRESS_POLL_SECONDS)

    summary = exhaustive_client.read_summary(output_dir)
    if summary is None:
        print(f"\n{exhaustive_client.describe_crash(output_dir)}")
        return
    print()
    for line in exhaustive_client.describe_result(summary, output_dir):
        print(line)


def read_arguments(argv: list[str]) -> argparse.Namespace:
    # An argument it doesn't know stops it here, before anything is paid for (#227).
    parser = argparse.ArgumentParser(prog="pdf-research", allow_abbrev=False)
    parser.add_argument("--exhaustive", action="store_true")
    parser.add_argument("--library")
    parser.add_argument("--list-libraries", action="store_true")
    return parser.parse_args(argv)


def choose_library(args: argparse.Namespace) -> int | None:
    """Say which library this run uses, and name it for the query and exhaustive processes when --library gave one.

    Returns an exit code when the run stops here: after --list-libraries, or for a library that doesn't exist.
    """
    first = libraries.from_env()
    if args.list_libraries:
        print("\n".join(libraries.describe(first)))
        return 0
    try:
        library = libraries.find(args.library, first) if args.library else libraries.active(first)
    except ValueError as exc:
        print(exc)
        print("\n".join(libraries.describe(first)))
        return 2
    if args.library:
        os.environ[libraries.CHOSEN_ENV] = library.name
    print(f"Library: {library.name}")
    return None


def read_question() -> str:
    """Ask for a question, and return it without surrounding spaces or a byte order mark in front.

    The end of the input counts as "quit".
    """
    line = read_line("\nQuestion (or quit): ", at_end="quit").strip()
    for mark in BYTE_ORDER_MARKS:
        line = line.removeprefix(mark)
    return line.strip()


def describe_nothing_to_search(payload: dict, library: str | None) -> str | None:
    """Say why a question was not run and what to do, or return None when it was run.

    library is the one --library named, if it did.
    """
    command = f'pdf-research-rebuild --library "{library}"' if library else "pdf-research-rebuild"
    if query_client.found_no_index(payload):
        return f"There is no index for these settings yet. Build it with {command}, then ask again."
    if query_client.found_every_pdf_failed(payload):
        return f"{payload['error']} To try again and see which PDFs fail, run {command}."
    return None


def main() -> int:
    """Run the interactive CLI loop that forwards questions to the one-shot query helper."""
    args = read_arguments(sys.argv[1:])
    stopped = choose_library(args)
    if stopped is not None:
        return stopped
    exhaustive_mode = args.exhaustive
    asked = 0
    total_cost = 0.0
    while True:
        if not exhaustive_mode:
            # Loads PaperQA while the question is being typed.
            query_client.prepare()
        q = read_question()
        if not q:
            continue
        if q.lower() == "quit":
            if asked:
                print(f"\nQuestions asked this session: {asked}. Total cost: {format_cost(total_cost)}")
            return 0
        if exhaustive_mode:
            run_exhaustive_question(q)
            continue
        asked += 1
        result = query_client.run(q)
        if result.returncode != 0 and not result.stdout.strip():
            print("\nQuery failed.")
            if result.stderr.strip():
                print(result.stderr.strip())
            continue
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            print("\nQuery failed.")
            if result.stderr.strip():
                print(result.stderr.strip())
            elif result.stdout.strip():
                print(result.stdout.strip())
            continue
        not_run = describe_nothing_to_search(payload, args.library)
        if not_run:
            # The question was not run, so it is not counted.
            asked -= 1
            print(f"\n{not_run}")
            continue
        # A failed question also says what it spent before failing.
        cost = payload.get("cost") or 0.0
        total_cost += cost
        if payload.get("ok"):
            print("\n" + payload["answer"])
            print(f"Cost: {format_cost(cost)}")
            if payload.get("save_error"):
                print(f"\n{ANSWER_NOT_SAVED_NOTE} {payload['save_error']}")
        else:
            print(f"\n{payload.get('error_type', 'Error')}: {payload.get('error', 'Unknown error')}")
            print(f"Cost: {format_cost(cost)}")


if __name__ == "__main__":
    raise SystemExit(main())

