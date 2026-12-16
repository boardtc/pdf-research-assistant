"""Which library and index settings the last built index used, so a change to them can be pointed out.

PaperQA names each index after its index settings (settings_groups.REINDEX_SETTINGS), so the
index folder name alone cannot say which setting changed. Whenever the active index holds PDFs,
the app writes its name and those settings to last_index.json, beside the index folders. When a
setting later changes, PaperQA looks for an index under a new name that is still empty, and
find_changes compares the settings in use with the recorded ones.

Putting a setting back brings back the recorded index name, and building the new index records
it instead, so either one ends the warning. Query-only settings are never recorded.

An index keeps its name when its PDF folder moves (index_folders.py), so the record also says which folder the
index is named after when that is not the PDF folder itself, and a move is not listed as a changed setting.
"""

import json
from pathlib import Path

from pdf_research_assistant import index_folders, settings_groups

RECORD_NAME = "last_index.json"


def describe_index_settings(settings: object) -> dict[str, str]:
    """Return each library and index setting in use as readable text, by key."""
    return {
        setting.key: settings_groups.describe_value(setting.read(settings))
        for setting in settings_groups.REINDEX_SETTINGS
    }


def load(active_index_dir: Path) -> dict | None:
    """Return the recorded index and its settings, or None when nothing usable was recorded."""
    return load_from(Path(active_index_dir).parent)


def load_from(index_root: Path) -> dict | None:
    """Return what load returns, given the folder the index folders are in."""
    try:
        record = json.loads((Path(index_root) / RECORD_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("index"), str):
        return None
    if not isinstance(record.get("values"), dict):
        return None
    return record


def remember(settings: object, active_index_dir: Path) -> bool:
    """Record the active index and its settings; call only when it holds PDFs. Return whether the file changed."""
    active_index_dir = Path(active_index_dir)
    record = {"index": active_index_dir.name, "values": describe_index_settings(settings)}
    recorded = load(active_index_dir)
    named_after = index_folders.find_folder(settings, recorded)
    if named_after != index_folders.full_path(settings.agent.index.paper_directory):
        record["named_after"] = named_after
    if recorded == record:
        return False
    try:
        (active_index_dir.parent / RECORD_NAME).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return False
    return True


def find_changes(settings: object, active_index_dir: Path) -> dict | None:
    """Return how the settings in use differ from the last built index; call only when the active index is empty.

    None means there is nothing to warn about: no index was recorded, or the recorded one is the active one.
    Otherwise "index" names the recorded index and "settings" lists each changed setting with its old and
    new value; the list may be empty if the record predates a setting.
    """
    record = load(active_index_dir)
    if record is None or record["index"] == Path(active_index_dir).name:
        return None
    now = describe_index_settings(settings)
    _folder, named_after = index_folders.recorded_folder(record)
    if named_after == index_folders.find_folder(settings, record):
        # The PDF folder moved, which does not change the index's name.
        now["paper_directory"] = record["values"]["paper_directory"]
    return {
        "index": record["index"],
        "settings": [
            {"key": setting.key, "label": setting.label, "was": record["values"][setting.key], "now": now[setting.key]}
            for setting in settings_groups.REINDEX_SETTINGS
            if setting.key in record["values"] and record["values"][setting.key] != now[setting.key]
        ],
    }
