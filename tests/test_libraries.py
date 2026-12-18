import json
import os
from pathlib import Path
from unittest import mock

import pytest

from pdf_research_assistant import libraries

pytestmark = pytest.mark.unit


@pytest.fixture
def setup(tmp_path):
    papers = tmp_path / "Course A"
    papers.mkdir()
    index = tmp_path / "index"
    first = libraries.first_library(papers, tmp_path / "manifest.csv", index)
    return {"first": first, "file": tmp_path / "libraries.json", "index": index, "root": tmp_path}


def _add(setup, name, folder=None, paper_list=""):
    folder = folder or setup["root"] / name
    Path(folder).mkdir(parents=True, exist_ok=True)
    return libraries.add(name, str(folder), paper_list, setup["first"], setup["index"], setup["file"])


def test_first_start_uses_env_setup_and_existing_index_without_writing(setup):
    found, active = libraries.load(setup["first"], setup["file"])

    assert found == [setup["first"]]
    assert active == "Course A"
    assert setup["first"].index_dir == setup["index"]
    assert setup["first"].paper_list == setup["root"] / "manifest.csv"
    assert not setup["file"].exists()


def test_first_library_without_folder_name_is_called_library():
    assert libraries.first_library(Path(""), None, Path("index")).name == "Library"


def test_unreadable_or_empty_file_falls_back_to_first(setup):
    setup["file"].write_text("not json", encoding="utf-8")
    assert libraries.load(setup["first"], setup["file"]) == ([setup["first"]], "Course A")
    setup["file"].write_text('{"libraries": []}', encoding="utf-8")
    assert libraries.load(setup["first"], setup["file"]) == ([setup["first"]], "Course A")


def test_add_saves_name_folder_and_paper_list_with_own_index_and_switches(setup):
    listed = setup["root"] / "b.csv"
    listed.write_text("file_location\n", encoding="utf-8")

    library = _add(setup, "Course B", paper_list=str(listed))

    assert library.paper_dir == setup["root"] / "Course B"
    assert library.paper_list == listed
    assert library.index_dir == setup["index"] / "libraries" / "Course B"
    saved = json.loads(setup["file"].read_text(encoding="utf-8"))
    assert saved["active"] == "Course B"
    assert [entry["name"] for entry in saved["libraries"]] == ["Course A", "Course B"]
    assert saved["libraries"][0]["index_dir"] == str(setup["index"])
    assert libraries.active(setup["first"], setup["file"]) == library


def test_add_without_paper_list(setup):
    assert _add(setup, "Course B").paper_list is None


@pytest.mark.parametrize("name", ["course a", "", "   ", "a/b", "bad?", "dots.", "x" * 61])
def test_add_refuses_bad_or_duplicate_name(setup, name):
    with pytest.raises(ValueError):
        libraries.add(name, str(setup["root"]), "", setup["first"], setup["index"], setup["file"])
    assert not setup["file"].exists()


def test_add_refuses_missing_folder_and_missing_paper_list(setup):
    with pytest.raises(ValueError, match="PDF folder"):
        libraries.add("B", str(setup["root"] / "nowhere"), "", setup["first"], setup["index"], setup["file"])
    with pytest.raises(ValueError, match="PDF folder"):
        libraries.add("B", "  ", "", setup["first"], setup["index"], setup["file"])
    with pytest.raises(ValueError, match="paper list"):
        libraries.add("B", str(setup["root"]), str(setup["root"] / "no.csv"), setup["first"], setup["index"], setup["file"])
    assert not setup["file"].exists()


def test_remove_takes_library_off_list_only(setup):
    library = _add(setup, "Course B")
    library.index_dir.mkdir(parents=True)
    (library.index_dir / "page_counts.json").write_text("{}", encoding="utf-8")
    (library.paper_dir / "a.pdf").write_bytes(b"%PDF")

    now = libraries.remove("course b", setup["first"], setup["file"])

    assert now.name == "Course A"
    assert libraries.load(setup["first"], setup["file"]) == ([setup["first"]], "Course A")
    assert (library.index_dir / "page_counts.json").exists()
    assert (library.paper_dir / "a.pdf").exists()


def test_remove_other_library_keeps_active(setup):
    _add(setup, "Course B")
    libraries.switch("Course A", setup["first"], setup["file"])
    _add(setup, "Course C")
    assert libraries.remove("Course B", setup["first"], setup["file"]).name == "Course C"


def test_remove_refuses_last_library_and_unknown_name(setup):
    with pytest.raises(ValueError, match="last library"):
        libraries.remove("Course A", setup["first"], setup["file"])
    _add(setup, "Course B")
    with pytest.raises(ValueError, match="no library"):
        libraries.remove("Course Z", setup["first"], setup["file"])


def test_switch_saves_the_library_in_use(setup):
    _add(setup, "Course B")
    assert libraries.switch("Course A", setup["first"], setup["file"]) == setup["first"]
    assert libraries.active(setup["first"], setup["file"]).name == "Course A"


def test_active_name_not_on_list_falls_back_to_first_saved(setup):
    _add(setup, "Course B")
    saved = json.loads(setup["file"].read_text(encoding="utf-8"))
    saved["active"] = "Gone"
    setup["file"].write_text(json.dumps(saved), encoding="utf-8")
    assert libraries.active(setup["first"], setup["file"]).name == "Course A"


def test_adding_back_a_removed_library_uses_its_index_again(setup):
    _add(setup, "Course B")
    libraries.remove("Course B", setup["first"], setup["file"])
    assert _add(setup, "Course B").index_dir == setup["index"] / "libraries" / "Course B"


def test_adding_back_the_removed_first_library_uses_its_index_in_index_dir(setup):
    _add(setup, "Course B")
    libraries.remove("Course A", setup["first"], setup["file"])

    again = libraries.add("Course A", str(setup["first"].paper_dir), "", setup["first"], setup["index"], setup["file"])

    assert again.index_dir == setup["index"]


def test_another_library_on_the_first_librarys_folder_gets_its_own_index(setup):
    other = libraries.add("Subset", str(setup["first"].paper_dir), "", setup["first"], setup["index"], setup["file"])

    assert other.index_dir == setup["index"] / "libraries" / "Subset"


def test_active_uses_the_library_the_command_line_named_over_the_one_saved(setup, monkeypatch):
    _add(setup, "Course B")
    libraries.switch("Course A", setup["first"], setup["file"])
    monkeypatch.setenv(libraries.CHOSEN_ENV, "course b")

    assert libraries.active(setup["first"], setup["file"]).name == "Course B"
    assert libraries.load(setup["first"], setup["file"])[1] == "Course A"


def test_describe_lists_the_libraries_and_marks_the_one_last_chosen_in_the_app(setup):
    _add(setup, "Course B")

    assert libraries.describe(setup["first"], setup["file"]) == [
        "Libraries:",
        "- Course A",
        "- Course B (last chosen in the app)",
    ]


@pytest.fixture
def env_setup(tmp_path, monkeypatch):
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)
    for name in ("PAPER_DIR", "INDEX_DIR", "MANIFEST_PATH"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_from_env_reads_the_env_setup(env_setup, monkeypatch):
    monkeypatch.setenv("PAPER_DIR", str(env_setup / "Course A"))
    monkeypatch.setenv("INDEX_DIR", str(env_setup / "index"))
    monkeypatch.setenv("MANIFEST_PATH", str(env_setup / "list.csv"))

    assert libraries.from_env() == libraries.Library(
        "Course A", env_setup / "Course A", env_setup / "list.csv", env_setup / "index"
    )


def test_from_env_uses_the_project_folder_for_an_unset_index_and_paper_list(env_setup, monkeypatch):
    monkeypatch.setenv("PAPER_DIR", str(env_setup / "Course A"))

    library = libraries.from_env()

    assert library.index_dir == libraries.PROJECT_ROOT / "index"
    assert library.paper_list == libraries.PROJECT_ROOT / "manifest.csv"


def test_from_env_says_when_paper_dir_is_not_set(env_setup):
    with pytest.raises(RuntimeError, match="PAPER_DIR is not set"):
        libraries.from_env()


@pytest.fixture
def project_in_a_project(env_setup, monkeypatch):
    """A project folder inside another one, as a worktree is, with the real `.env` loading switched back on."""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", dotenv.main.load_dotenv)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    inner = env_setup / "outer" / "worktrees" / "inner"
    inner.mkdir(parents=True)
    (env_setup / "outer" / ".env").write_text("PAPER_DIR=outer-papers\nINDEX_DIR=outer-index\n", encoding="utf-8")
    monkeypatch.setattr(libraries, "PROJECT_ROOT", inner)
    # Any variable the .env sets is put back after the test.
    with mock.patch.dict(os.environ):
        yield inner


def test_from_env_reads_the_projects_own_env_file(project_in_a_project):
    (project_in_a_project / ".env").write_text("PAPER_DIR=own-papers\n", encoding="utf-8")

    library = libraries.from_env()

    assert library.paper_dir == Path("own-papers")
    assert library.index_dir == project_in_a_project / "index"


def test_from_env_ignores_an_env_file_in_a_folder_above_the_project(project_in_a_project):
    with pytest.raises(RuntimeError, match="PAPER_DIR is not set"):
        libraries.from_env()


def test_from_env_keeps_a_variable_that_is_already_set(project_in_a_project, monkeypatch):
    (project_in_a_project / ".env").write_text("PAPER_DIR=own-papers\n", encoding="utf-8")
    monkeypatch.setenv("PAPER_DIR", "set-papers")

    assert libraries.from_env().paper_dir == Path("set-papers")
