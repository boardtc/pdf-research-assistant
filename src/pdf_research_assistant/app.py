import base64
import importlib.util
import json
import os
import re
import subprocess
import traceback
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import streamlit as st

from pdf_research_assistant import (
    answer_templates,
    bootstrap,
    estimate,
    exhaustive_client,
    grounding_modes,
    identical_pdfs,
    index_names,
    index_record,
    libraries,
    local_llm,
    openai_use,
    prompt_hooks,
    quality_presets,
    query_client,
    rate_profiles,
    rebuild_client,
    rebuild_estimate,
    research_presets,
    saved_answers,
    saved_settings,
    scope_change,
    settings_groups,
)
from pdf_research_assistant.costs import format_cost

os.environ.setdefault("PQA_INDEX_DONT_CACHE_INDEXES", "true")

QUERY_MODE = "Query"
LIBRARY_LABEL = "Library"
LIBRARY_HELP = (
    "Each library is a PDF folder, with all its subfolders at any depth, and an optional paper list, and has its "
    "own index. Questions, Rebuild the index and Search previous answers use only the library chosen here."
)
LIBRARY_BUSY_NOTE = "Switching library is off while a rebuild or an exhaustive run is going or waiting to start."
LIBRARY_ADD_TITLE = "Add library"
LIBRARY_ADD_LABEL = "Add library"
LIBRARY_REMOVE_LABEL = "Remove library"
LIBRARY_REMOVE_CONFIRM = (
    "Remove the library **{name}** from the list? Its PDFs and its index files stay where they are, "
    "and adding it again with the same name and PDF folder uses its index again."
)
EXHAUSTIVE_MODE = "Exhaustive"
PROGRESS_POLL_SECONDS = 2
INSTANT_SETTINGS_TITLE = "Applies to your next question"
INSTANT_SETTINGS_NOTE = (
    "Change these whenever you like. They take effect on your next question, and the index is not rebuilt."
)
INDEX_NAME_LABEL = "Index name"
INDEX_NAME_HELP = (
    "A name of your own for this index, shown instead of its folder name across the app. It stays with this "
    "index folder: change the library and index settings and the page shows the other index's name, put them "
    "back and this name comes back. Names are kept in `index_names.json` beside the index folders. "
    "Leave it empty to show the folder name."
)
INDEX_NAME_SAVE_LABEL = "Save name"
INDEX_NAME_SAVED_NOTICE = "Index name saved."
INDEX_NAME_REMOVED_NOTICE = "Index name removed. The index is shown by its folder name again."
INDEX_NAME_SAVE_FAILED_NOTICE = "The index name could not be saved:"
# Characters Streamlit's Markdown would read as formatting, including the colon of :red[...] and badges.
MARKDOWN_SPECIAL_CHARACTERS = set("\\`*_{}[]()<>#+-.!|~:$")
REINDEX_SETTINGS_TITLE = "Needs an index rebuild"
REINDEX_SETTINGS_NOTE = (
    "These decide how your PDFs are read and stored in the index. Changing any of them means the app has to "
    "index every PDF again, which can take a long time and costs money unless your models are local. Nothing "
    "changes until you click **Save index settings**. The ones without a control are fixed in `.env` or in the "
    "app itself."
)
REBUILD_BADGE = ":orange-badge[Needs rebuild]"
INDEX_CHANGES_NOTE = (
    "To keep using that index, put these settings back as they were, in the sidebar. Otherwise the app has to "
    "index every PDF again with the new settings, which can take a long time and may cost money for embeddings. "
    "Click **Rebuild the index** below to start that."
)
INDEX_SETTING_KEYS = [setting.key for setting in settings_groups.REINDEX_SETTINGS if setting.write is not None]
# A local picture model belongs with them when they go back to the defaults, though changing it needs no rebuild.
INDEX_RESET_KEYS = INDEX_SETTING_KEYS + [setting.key for setting in settings_groups.PICTURE_SETTINGS]
INDEX_SETTINGS_SAVE_LABEL = "Save index settings"
INDEX_SETTINGS_RESET_LABEL = "Go back to the default index settings"
INDEX_SETTINGS_SAVED_NOTICE = (
    "Index settings saved. PaperQA now looks for an index built with them, so your PDFs have to be indexed "
    "again before they can be searched. Click **Rebuild the index** to do that."
)
SCOPE_SETTINGS_PANEL = "Which PDFs are searched"
SCOPE_SETTINGS_NOTE = (
    "These do not start a new index. They change which PDFs the index you are using holds, once you click "
    "**Rebuild the index**: it adds the PDFs that came into scope, which costs money unless your models are "
    "local, and removes the ones that left. Until then questions search the index as it is. You "
    "are shown how many before anything is saved."
)
SCOPE_SETTINGS_SAVE_LABEL = "Save scope"
SCOPE_CONFIRM_LABEL = "Save the new scope"
SCOPE_NO_PAPER_LIST_NOTE = "No paper list was found, so every PDF in the folder is in scope."
SCOPE_SAVED_NOTICE = "Scope saved. Click **Rebuild the index** to bring the index into line with it."
SCOPE_EMPTY_INDEX_NOTICE = (
    "Scope saved. The index holds no PDFs yet, so nothing in it changes; the first build uses this scope."
)
SCOPE_NO_CHANGE_NOTICE = "Scope saved. No PDF is added to or removed from the index."
SCOPE_NOTHING_LEFT_NOTE = (
    "The paper list names PDFs only inside subfolders, so turning subfolders off would leave no PDF to search. "
    "Nothing was changed."
)
# Finishes the message about a missing PDF folder (rebuild_client.describe_missing_folder).
SCOPE_FOLDER_MISSING_RESULT = "the scope was not saved: what it would do to the index can't be worked out"
SCOPE_FOLDER_EMPTY_NOTE = (
    "There are no PDFs in the PDF folder “{folder}” or its subfolders, so the scope was not saved: what it would do to "
    "the index can't be worked out. Put the PDFs back, wait for a synced folder to finish loading, or correct the "
    "library's PDF folder."
)
REBUILD_LABEL = "Rebuild the index"
REBUILD_HELP = (
    "Indexes your PDFs with the library and index settings saved here. PDFs already in the index are left "
    "alone; new ones, and ones that failed before, are indexed. You are shown what it involves and asked "
    "to confirm before anything starts."
)
REBUILD_CONFIRM_LABEL = "Start paid rebuild"
REBUILD_CONFIRM_FREE_LABEL = "Start rebuild"
REBUILD_TIME_NOTE = (
    "A large library can take hours. Questions are switched off until the rebuild finishes, and it carries on "
    "if you close this page."
)
REBUILD_RUNNING_NOTE = "The index is being rebuilt. Questions and index settings are switched off until it finishes."
REBUILD_QUESTION_NOTE = "Your question was not sent, because the index is being rebuilt. Ask it again afterwards."
# Streamlit's question box starts one line tall and stops growing at about six lines, too small for a long,
# multi-part question. This starts it about seven lines tall and lets it grow with the text to about half the
# window before it scrolls. A fixed pixel height (st.chat_input's height argument) would stop it growing at all.
QUESTION_BOX_STYLE = (
    '<style>[data-testid="stChatInputTextArea"] '
    "{ min-height: 9.5rem !important; max-height: 60vh !important; }</style>"
)
REBUILD_LOCKED_NOTE ="These cannot be changed while the index is being rebuilt."
REBUILD_FINISHED_NOTICE = "The index rebuild has finished."
REBUILD_FAILED_NOTICE = "The index rebuild stopped unexpectedly, so the index may be incomplete."
REBUILD_NO_FOLDER_NOTICE = (
    "The index rebuild did not start, because the PDF folder could not be found. Nothing was indexed or removed "
    "from the index, and it cost nothing. The log below names the folder."
)
REBUILD_NO_PDFS_NOTICE = (
    "The index rebuild did not start, because the PDF folder has no PDFs to index. Nothing was indexed or removed "
    "from the index, and it cost nothing. The log below says more."
)
REBUILD_FOLDER_GONE_NOTICE = (
    "The index rebuild stopped part way, because the PDF folder disappeared. PDFs already indexed are saved. "
    "Reconnect the drive or synced folder it is on."
)
REBUILD_NOTHING_CHANGED_NOTE = "Nothing was indexed or removed from the index, and it cost nothing."
REBUILD_SKIPPED_TITLE = "Show the PDFs that disappeared"
REBUILD_STOP_LABEL = "Stop rebuild"
REBUILD_STOP_HELP = (
    "Starts no more PDFs. The ones already under way are finished and saved, which can take a minute or two. "
    "Nothing is killed, so the index is never cut off mid-write. Start a rebuild again later to carry on."
)
REBUILD_STOP_NOTE = "Stopping keeps the PDFs already indexed. You pay only for the PDFs already started."
REBUILD_STOPPING_NOTE = (
    "Stopping: no new PDFs are being started, and the ones under way are being finished and saved. "
    "This page updates when the rebuild has ended."
)
REBUILD_STOPPED_USABLE_NOTICE = (
    "The index rebuild was stopped. The index can still be used: it holds {count} PDFs. "
    "Rebuild again to index the rest."
)
REBUILD_STOPPED_EMPTY_NOTICE = (
    "The index rebuild was stopped before any PDF was saved, so the index is still empty and nothing is damaged. "
    "Rebuild again to index your PDFs."
)
REBUILD_STOPPED_UNUSABLE_NOTICE = (
    "The index rebuild was stopped, but the index's file list cannot be read, so the index may be damaged."
)
REBUILD_INDEX_STATE_USABLE = "The index can still be used: it holds {count} PDFs."
REBUILD_INDEX_STATE_LEFT = (
    "The index can still be used: it holds {count} of {total} PDFs. Rebuild again to index the other {left}."
)
REBUILD_INDEX_STATE_UNUSABLE = (
    "The index's file list cannot be read, so the index may be damaged. Rebuild it before asking questions."
)
REBUILD_OTHER_INDEX_NOTE = (
    "This rebuild was of the index {index}. The settings have changed since, so the rest of this page is about "
    "the index now in use."
)
REBUILD_DISMISS_LABEL = "Dismiss"
REBUILD_DISMISS_HELP = (
    "Takes this result off the page, in every browser tab. The end of `rebuild.log`, in the library's index folder, "
    "keeps it until the next rebuild."
)
REBUILD_LOG_TITLE = "Show the end of the rebuild log"
REBUILD_COST_MISSING_NOTE = "The rebuild ended without recording what it cost. Its log may say more."
# The confirm step's estimate, kept with the index it is for, so the PDFs are read once per confirm step.
REBUILD_ESTIMATE_STATE = "rebuild_estimate"
INDEX_SETTINGS_UNCHANGED_NOTE = "These are the settings already in use, so nothing was saved."
MEDIA_PACKAGE_NOTE = (
    "Images and tables cannot be read yet, because the `pypdfium2` package is not installed. Install it with "
    "`pip install paper-qa-pypdf[media]`, restart the app and save again. Nothing was changed."
)
MEDIA_GUIDE = (
    "**When to turn images and tables on:** for PDFs where the answers are in charts, diagrams, tables or "
    "slides rather than in the text. Leave it off for papers and books that are mostly text: it makes "
    "indexing slower and every question that finds a picture cost more. Without whole-page pictures, each "
    "picture stored in the PDF (photos, scanned pages, pasted-in charts) and each table with ruled lines is "
    "cut out on its own. Charts and diagrams drawn with lines and shapes, and tables without lines, are "
    "missed. Whole-page pictures catch everything on a page, at the cost of a larger picture for every page."
)
SOURCE_SETTING_KEYS = ["evidence_k", "answer_max_sources"]
SOURCE_SETTINGS_NOTE = "Exhaustive search ignores these two numbers, because it checks every passage in scope."
SOURCES_LIMITED_NOTE = (
    "Limited to {limit}, because only {passages} gathered. Your choice of {choice} comes back when you gather "
    "{choice} or more."
)
SAVED_SETTING_KEYS = [setting.key for setting in settings_groups.INSTANT_SETTINGS if setting.write is not None]
SETTINGS_RESET_LABEL = "Go back to the default settings"
NO_PRESET_NOTE = (
    "Your own mix of settings, not one of the presets. Pick a preset to use its settings instead of the "
    "numbers and answer length below."
)
CHANGED_PRESET_NOTE = (
    "{name}, with the numbers or answer length below changed by you. Pick a preset to go back to its settings."
)
NO_PROFILE_NOTE = "The speed limits in use match none of the profiles. Pick one to use its limits."
RESEARCH_PRESETS_TITLE = "Research presets"
RESEARCH_PRESETS_PANEL = "Save, use or change research presets"
RESEARCH_PRESETS_NOTE = (
    "A research preset keeps the settings below under a name, so you can switch between workflows: the "
    "quality preset, sources, answer length, answer template, grounding and before-answer prompt, and if you "
    "choose, the library and index settings and the answer model (OpenAI or a local model). Speed limits are "
    "left out, because they follow your OpenAI account. Settings you have not changed are kept as PaperQA's "
    "defaults, so using the preset puts them back to the defaults too."
)
NO_RESEARCH_PRESETS_NOTE = "**Research preset:** none saved yet."
NO_ACTIVE_RESEARCH_PRESET_NOTE = "**Research preset:** none. The settings in use match no saved preset."
RESEARCH_PRESET_PICK_LABEL = "Saved preset"
RESEARCH_PRESET_USE_LABEL = "Use this preset"
RESEARCH_PRESET_USE_HELP = "Puts every setting this preset holds in place of the one in use."
RESEARCH_PRESET_IN_USE_NOTE = "This preset is in use."
RESEARCH_PRESET_REBUILD_NOTE = (
    "Using this preset changes the library and index settings, so the PDFs must be indexed again before "
    "questions use them."
)
RESEARCH_PRESET_LOCKED_NOTE = (
    "This preset changes the library and index settings, so it cannot be used while the index is being rebuilt."
)
RESEARCH_PRESET_RENAME_LABEL = "New name"
RESEARCH_PRESET_RENAME_BUTTON = "Rename"
RESEARCH_PRESET_DELETE_LABEL = "Delete this preset"
RESEARCH_PRESET_DELETE_CONFIRM = "Delete for good"
RESEARCH_PRESET_DELETE_CANCEL = "Keep it"
RESEARCH_PRESET_SAVE_TITLE = "**Save the settings in use as a preset**"
RESEARCH_PRESET_NAME_LABEL = "Preset name"
RESEARCH_PRESET_NAME_HELP = (
    f"Up to {research_presets.MAX_NAME_LENGTH} characters. Saving with the name of a saved preset replaces "
    "that preset with the settings in use."
)
RESEARCH_PRESET_INDEX_LABEL = "Include the library and index settings"
RESEARCH_PRESET_INDEX_HELP = (
    "Using the preset then also puts back the chunk size, overlap, embedding model, images and tables and "
    "picture model settings. If they differ from the ones in use, the PDFs must be indexed again."
)
RESEARCH_PRESET_MODEL_LABEL = "Include the answer model"
RESEARCH_PRESET_MODEL_HELP = (
    "Using the preset then also switches answers to the model in use now: OpenAI, or the local model set up "
    "under Local LLM setup."
)
RESEARCH_PRESET_SAVE_LABEL = "Save preset"
RESEARCH_PRESET_FAILED_NOTE = "The preset could not be saved:"
RESEARCH_PRESET_FILES_PANEL = "Import or export research presets"
RESEARCH_PRESET_FILES_NOTE = (
    "Export presets to a file to back them up or use them on another computer, and import that file to "
    "add them here. The file holds only the setting choices: no API keys and no folder paths."
)
RESEARCH_PRESET_EXPORT_TITLE = "**Export**"
RESEARCH_PRESET_EXPORT_PICK_LABEL = "Presets to export"
RESEARCH_PRESET_EXPORT_MODEL_LABEL = "Include local model addresses"
RESEARCH_PRESET_EXPORT_MODEL_HELP = (
    "Some of these presets use a local model to write answers, find passages or describe pictures. Its server "
    "address, such as http://localhost:11434, usually only works on this computer. Leave this off and those "
    "presets keep whatever model is in use for that where they are imported."
)
RESEARCH_PRESET_EXPORT_LABEL = "Export presets"
RESEARCH_PRESET_EXPORT_FILE_NAME = "research-presets.json"
RESEARCH_PRESET_EXPORT_NONE_NOTE = "Pick at least one preset to export."
RESEARCH_PRESET_IMPORT_TITLE = "**Import**"
RESEARCH_PRESET_IMPORT_FILE_LABEL = "Presets file"
RESEARCH_PRESET_IMPORT_FILE_HELP = "A file made with Export presets. Nothing is saved until you click Import presets."
RESEARCH_PRESET_IMPORT_REFUSED_NOTE = "This file cannot be imported, so nothing was saved:"
RESEARCH_PRESET_IMPORT_REPLACE_LABEL = "Replace saved presets with the same name"
RESEARCH_PRESET_IMPORT_MODEL_NOTE = (
    "Using {count} of these presets switches to a local model at the address it holds. Check that "
    "address works on this computer."
)
RESEARCH_PRESET_IMPORT_LABEL = "Import presets"
RESEARCH_PRESET_IMPORT_FAILED_NOTE = "The presets could not be saved:"
NO_TEMPLATE_NOTE = "The answer prompt in use matches none of the templates. Pick one to use it."
NO_MODE_NOTE = "The system prompt and relevance cutoff in use match no grounding mode. Pick one to use it."
PRE_PROMPT_OFF_NOTE = "Off. Type a prompt to have PaperQA prepare the answer with an extra call to the answer model."
PRE_PROMPT_ON_NOTE = (
    "On: each question makes one more call to the answer model before the answer is written. "
    "Empty the box to turn it off."
)
PRE_PROMPT_REFUSED_NOTE = "This before-answer prompt was not saved, so the one in use is unchanged."
LOCAL_PROFILE_NOTE = (
    "Answers come from a local model, which has no account limits. Only the number of requests sent at once "
    "matters: a lower profile sends fewer, which a small local server may handle better."
)
ONE_OFF_TITLE = "Change for the next question only"
ONE_OFF_TOGGLE_LABEL = "Use different settings for my next question"
ONE_OFF_NOTE = (
    "Try other values on one question without changing your usual settings above. They are used for your "
    "next question only, marked under that answer, and then switched off again. "
    "Exhaustive search ignores them."
)
NO_CHUNK_TEXT_NOTE = "No chunk text came back with this passage."
NO_MEDIA_NOTE = (
    "No images or tables are stored with this chunk. They are only kept when the index is built with "
    "the Images and tables setting turned on."
)
IMAGE_FAILED_NOTE = "This image could not be shown."
SCORE_NOTE = (
    "Relevance score: the 0 to 10 rating the summary model gave each passage for your question while "
    "summarising it, not a measure of how closely the search matched. Scores tend to bunch at 0 or "
    "8 to 9, so treat them as a rough guide."
)
ANSWER_SETTINGS_TITLE = "Show settings used"
ANSWER_SEARCH_TITLE = "Search previous answers"
ANSWER_SEARCH_NOTE = (
    "Every answer to a question asked in Query mode, here or from the command line, is kept in PaperQA's "
    "index of past answers: the `answers` folder in the index folder. It stays after a restart, and Clear chat "
    "does not remove it; Delete this answer, under a found answer, does. Answers from every index of this library are searched, and each says which index it came from. "
    "Exhaustive-search reports are kept in their own folder and are not searched here. "
    "Searching makes no API calls and does not change the PDF index or the next question."
)
ANSWER_SEARCH_LABEL = "Words to look for"
ANSWER_SEARCH_HELP = (
    "Looks for whole words in the questions and answers, so paper does not find papers. "
    "An answer with more of the words, or rarer ones, comes first. "
    "AND, OR and NOT in capitals work as they do in a search engine."
)
ANSWER_SEARCH_BUTTON = "Search"
ANSWER_SEARCH_EMPTY_NOTE = "Type a word or two to look for."
ANSWER_SEARCH_FAILED_NOTE = "The previous answers could not be searched:"
ANSWER_SEARCH_UNREADABLE_NOTE = (
    "PaperQA could not read this search. AND, OR and NOT in capitals need a word on each side; "
    "type them in small letters to look for them as words."
)
ANSWER_SEARCH_CLEAR_LABEL = "Clear search results"
ANSWER_DELETE_LABEL = "Delete this answer"
ANSWER_DELETE_CONFIRM = "Delete for good"
ANSWER_DELETE_CANCEL = "Keep it"
ANSWER_DELETE_FAILED_NOTE = "The answer could not be deleted and is still kept:"
ANSWER_DELETE_LEFT_NOTE = (
    "Nothing finds or shows it any more, but some of its files were in use by another program and are left "
    "in the answers folder:"
)
ANSWER_NOT_SAVED_NOTE = "This answer could not be kept for searching later:"
NO_ANSWER_DETAILS_NOTE = (
    "Kept by PaperQA itself rather than this app, so there is no date, passage list or settings list to show."
)
ESTIMATE_LABEL = "**Next question:**"
ESTIMATE_DETAILS_TITLE = "What this estimate is based on"
EXHAUSTIVE_ESTIMATE_NOTE = (
    "Exhaustive search reads every passage in scope, so it costs and takes far more than a question. "
    "After you ask, it shows its own estimate and waits for you to confirm."
)
EXHAUSTIVE_LOCAL_ESTIMATE_NOTE = (
    "Exhaustive search reads every passage in scope, so it takes far longer than a question. After you ask, it "
    "shows how many passages there are and waits for you to confirm."
)
EXHAUSTIVE_RUN_LABEL = "Run paid search"
EXHAUSTIVE_RUN_FREE_LABEL = "Run search"
LOCAL_LLM_GUIDE = (
    "Use a model running on your own computer to write answers, instead of OpenAI.\n\n"
    "1. Install and start [Ollama](https://ollama.com), or another local server such as LM Studio.\n"
    "2. Download a model that supports tool calling, for example `ollama pull llama3.2`.\n"
    "3. Fill in the details below and click **Check connection**.\n"
    "4. When the check says it is ready, click **Use this local model**.\n\n"
    "**How this differs from OpenAI**\n\n"
    "- The local model takes over every model step in PaperQA: it reads each passage, writes the answer "
    "and plans the searches.\n"
    "- Your index is not rebuilt, because finding passages still uses OpenAI embeddings. To send nothing to "
    "OpenAI, and need no OpenAI key, set up a **Local embedding model** too, further down the sidebar. The line "
    "above the question box always says what is sent.\n"
    "- The answer model has no cost, so the **Next question** estimate gives no cost figure for it.\n"
    "- Local models are usually slower than OpenAI, and small ones may give weaker answers or lose track "
    "of PaperQA's instructions.\n"
    "- **Speed limits** then only sets how many requests are sent at once; OpenAI's account limits "
    "no longer apply.\n\n"
    "**Tips for small or slow models**\n\n"
    "- If the model can plan its own searches, start with the **Balanced** quality preset, 5 **Passages "
    "gathered** and **Low limits**, which sends fewer requests at once.\n"
    "- Other small models lose their way when they plan their own searches: the answer says there are no "
    "papers, or no answer is written. If that happens, choose the **Fast** quality preset, which runs "
    "PaperQA's steps in a fixed order. Some models do worse with Fast.\n"
    "- Some models think before every reply, which can make each passage many times slower. Tick **Turn off "
    "thinking** to turn this off. A few models ignore it and need it turned off on the model server.\n"
    "- The app asks Ollama for enough context for your passages. On any other server, set the model's context "
    "length yourself: at least 8,192 tokens, and more with a larger **Chunk size**.\n"
    "- PaperQA stops searching after 500 seconds and answers from what it has, so a slow model may give a "
    "weaker answer.\n"
    "- Keep **Images and tables** off for models that only read text."
)
LOCAL_LLM_PROVIDER_HELP = (
    "The program that runs the model on your computer. Pick **Ollama** if you use Ollama. Pick "
    "**OpenAI-compatible server** for LM Studio, llama.cpp or any other server that offers the OpenAI API. "
    "PaperQA talks to the two kinds differently, so this must match your server."
)
LOCAL_LLM_ADDRESS_HELP = (
    "Where your local server is listening. The box starts with the usual address for the server type: "
    "Ollama uses http://localhost:11434 and LM Studio uses http://localhost:1234/v1. Change it only if "
    "you changed the port or the server runs on another computer. An OpenAI-compatible address usually "
    "ends in /v1."
)
LOCAL_LLM_MODEL_HELP = (
    "The model's name exactly as your server lists it, for example `llama3.2`. With Ollama, run "
    "`ollama list` to see your models. The model must already be downloaded and should support tool "
    "calling, because PaperQA uses tools to search your papers. Bigger models give better answers but "
    "run more slowly."
)
LOCAL_LLM_CHECK_HELP = (
    "Asks the server which models it has and says whether these details will work. Nothing is saved "
    "and no question is sent."
)
LOCAL_LLM_SAVE_HELP = (
    "Checks the connection again and, if it works, saves these details. The app, the command line and "
    "exhaustive search then use this model for answers. Your index is not rebuilt."
)
LOCAL_LLM_CLEAR_HELP = "Forgets the local model details, so answers come from OpenAI again."
THINKING_OFF_LABEL = "Turn off thinking"
THINKING_OFF_HELP = (
    "Asks the model to reply at once instead of thinking first, which can be many times faster. Only for models "
    "that think before they reply. Leave it off for any other model: most servers ignore it, but one may refuse it."
)
LOCAL_CHECK_SPINNER = "Asking the model. The first time can take a minute while it loads..."
LOCAL_SAVE_HELP = "Checks the model again and, if it works, saves these details."


@dataclass(frozen=True)
class LocalIndexModel:
    """The words and the check for a local model used while indexing, which is saved under a setting's key."""

    title: str
    guide: str
    model_help: str
    check_help: str
    clear_help: str
    saved_notice: str
    cleared_notice: str
    # Takes the details typed and the PaperQA settings, and returns whether they work and a message.
    check: Callable[[dict, object], tuple[bool, str]]
    offer_thinking: bool = False


LOCAL_INDEX_MODELS = {
    "embedding": LocalIndexModel(
        title="Local embedding model",
        guide=(
            "Use a model on your own computer to make your PDFs searchable and to find passages, instead of "
            "sending their text to OpenAI.\n\n"
            "1. Install and start [Ollama](https://ollama.com), or another local server.\n"
            "2. Download an embedding model, for example `ollama pull qwen3-embedding:0.6b`.\n"
            "3. Fill in the details and click **Check embedding model**.\n"
            "4. Click **Use this embedding model**, then **Rebuild the index**.\n\n"
            "PaperQA keeps a separate index for each embedding model, so your PDFs have to be indexed once with "
            "this one. The index you have now is kept, and switching back needs no rebuild. Indexing costs nothing "
            "but can take hours for a large library on a computer without a graphics card."
        ),
        model_help=(
            "The embedding model's name exactly as your server lists it, for example `qwen3-embedding:0.6b`. With "
            "Ollama, run `ollama list` to see your models. It must be made for embeddings: the model that writes "
            "answers usually is not."
        ),
        check_help=(
            "Asks the server whether it has the model, then has it embed a made-up passage as long as yours, to make "
            "sure it can read a whole one. Nothing is saved and none of your text is sent."
        ),
        clear_help=(
            "Forgets the local embedding model, so your PDFs' text goes to OpenAI's `text-embedding-3-small` again. "
            "Both indexes are kept."
        ),
        saved_notice=(
            "Passages will now be found with this local model. If your PDFs are not indexed with it yet, click "
            "**Rebuild the index**. The index you had is kept."
        ),
        cleared_notice="Passages will now be found with OpenAI again. The index built with the local model is kept.",
        check=lambda config, settings: local_llm.check_embedding(config, settings.parsing.reader_config["chunk_chars"]),
    ),
    "enrichment_llm": LocalIndexModel(
        title="Local picture model",
        guide=(
            "Use a model on your own computer to describe images and tables while indexing, instead of sending "
            "them to OpenAI. It is only used when **Images and tables** is on with enrichment.\n\n"
            "The model must read images as well as text. The index is kept: PDFs already in it keep their "
            "descriptions, and PDFs indexed from now on get theirs from this model. When you ask a question, "
            "pictures go to the model that writes the answers, so that one must read images too."
        ),
        model_help=(
            "The model's name exactly as your server lists it. It must read images: Ollama marks these models with "
            "**vision** on its website and in `ollama show`."
        ),
        check_help=(
            "Asks the server whether it has the model and whether it reads pictures. Nothing is saved and none of "
            "your pictures is sent."
        ),
        clear_help="Forgets the local picture model, so pictures that are described go to OpenAI again.",
        saved_notice="Pictures will now be described by this local model.",
        cleared_notice="Pictures that are described will now go to OpenAI again.",
        check=lambda config, _settings: local_llm.check_pictures(config),
        offer_thinking=True,
    ),
}


# Shown in place of an answer when there is no index to search. The second is for a page that offers no rebuild,
# because the PDF folder is missing or has no PDFs to index; the top of the page then says which.
NO_INDEX_NOTE = f"There is no index for these settings yet. Click **{REBUILD_LABEL}** first, then ask again."
NO_INDEX_NO_REBUILD_NOTE = (
    "There is no index for these settings yet, and one can't be built until the problem shown at the top of the page "
    "is fixed."
)
FAILED_FILES_LABEL = "Show failed PDFs"
# Follows the reason, when the index lists only PDFs that failed to index.
EVERY_PDF_FAILED_NOTE = f"See **{FAILED_FILES_LABEL}** at the top of the page."


def flatten_exception_messages(exc, depth=0):
    indent = "  " * depth
    lines = [f"{indent}{type(exc).__name__}: {exc}"]
    children = getattr(exc, "exceptions", None)
    if children:
        for child in children:
            lines.extend(flatten_exception_messages(child, depth + 1))
    return lines


def copy_to_clipboard(text: str) -> None:
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Set-Clipboard -Value ([Console]::In.ReadToEnd())",
        ],
        input=text,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def render_copy_button(text: str, key: str) -> None:
    if st.button("Copy answer", key=key):
        try:
            copy_to_clipboard(text)
        except Exception as exc:
            st.error(f"Copy failed: {exc}")
        else:
            st.toast("Answer copied")


def describe_score(ctx: dict) -> str | None:
    """Return a passage's relevance score as text, or None when PaperQA set none.

    PaperQA uses -1 for a score that was never set; answers saved before scores were kept have none.
    """
    score = ctx.get("score")
    if isinstance(score, bool) or not isinstance(score, int) or score < 0:
        return None
    return f"{score} out of 10"


def describe_chunk_facts(ctx: dict) -> list[tuple[str, str]]:
    """Return the labelled facts shown at the top of the chunk view, in order.

    Anything else known about a chunk is added here as one more pair.
    """
    facts = [("Source", ctx.get("name", "Source"))]
    if "cited" in ctx:
        facts.append(("Cited in the answer", "yes" if ctx["cited"] else "no"))
    score = describe_score(ctx)
    if score:
        facts.append(("Relevance score", score))
    return facts


def describe_media(media: dict) -> str:
    label = (media.get("kind") or "Image").capitalize()
    if media.get("page") is not None:
        label += f", page {media['page']}"
    return label


def media_image(media: dict):
    """Return a chunk's image: its link, the picture kept with a saved answer, or the bytes carried inline."""
    if media.get("url"):
        return media["url"]
    if media.get("picture"):
        return saved_answers.load_picture(bootstrap.INDEX_DIR, media["picture"])
    return base64.b64decode(media["image"], validate=True)


def render_media_image(media: dict) -> None:
    """Show a chunk's image, or say that it could not be shown."""
    try:
        st.image(media_image(media))
    except Exception:
        st.caption(IMAGE_FAILED_NOTE)


def render_chunk_media(media_items: list[dict]) -> None:
    if not media_items:
        st.caption(NO_MEDIA_NOTE)
        return
    for media in media_items:
        st.markdown(f"**{describe_media(media)}**")
        if media.get("url") or media.get("picture") or media.get("image"):
            render_media_image(media)
        if media.get("text"):
            st.markdown(escape_dollars(media["text"]))
        if media.get("description"):
            st.caption(media["description"])


@st.dialog("Chunk details", width="large")
def show_chunk_details(ctx: dict) -> None:
    """Show one retrieved chunk as the query returned it: its facts, then its text, then its media."""
    st.caption(" · ".join(f"{label}: {value}" for label, value in describe_chunk_facts(ctx)))
    if describe_score(ctx):
        st.caption(SCORE_NOTE)
    st.subheader("Chunk text")
    if ctx.get("raw_text"):
        # Plain text, so nothing in the PDF text is read as Markdown or maths.
        st.text(ctx["raw_text"])
    else:
        st.caption(NO_CHUNK_TEXT_NOTE)
    st.subheader("Images and tables")
    render_chunk_media(ctx.get("media") or [])


def render_source_passages(contexts, key: str = "passages"):
    """List each passage's summary and relevance score with a button that opens the chunk behind it."""
    if not contexts:
        return
    with st.expander("Show source passages"):
        if any(describe_score(ctx) for ctx in contexts):
            st.caption(SCORE_NOTE)
        for position, ctx in enumerate(contexts):
            st.subheader(ctx.get("name", "Source"))
            score = describe_score(ctx)
            if score:
                st.caption(f"Relevance score: {score}")
            st.write(ctx.get("context", ""))
            if st.button("Open chunk", key=f"open_chunk_{key}_{position}"):
                show_chunk_details(ctx)


def render_answer_settings(recorded: dict | None) -> None:
    """List the index and settings a query used, as the query process recorded them.

    Answers saved without a record, such as exhaustive-search answers, show nothing.
    """
    if not recorded:
        return
    with st.expander(ANSWER_SETTINGS_TITLE):
        # The index's name now, so an index named after the answer was given is shown by that name too.
        friendly_name = index_names.load(bootstrap.INDEX_DIR).get(recorded["index"])
        st.markdown(f"**Index:** {describe_index_name(recorded['index'], friendly_name)}")
        for item in recorded["values"]:
            st.markdown(settings_groups.describe_recorded_setting(item))


def describe_asked_at(asked_at: str | None) -> str | None:
    """Return when a kept answer was asked, such as 24 Nov 2026, 14:05, or None if that is not known."""
    if not asked_at:
        return None
    try:
        when = datetime.fromisoformat(asked_at)
    except (TypeError, ValueError):
        return None
    return when.strftime("%d %b %Y, %H:%M")


def describe_found_answer(answer: dict, names: dict) -> str:
    """Return the line under a found answer's question: when it was asked, on which index, and its cost."""
    parts = []
    asked = describe_asked_at(answer.get("asked_at"))
    if asked:
        parts.append(f"Asked {asked}")
    index = (answer.get("settings") or {}).get("index")
    if index:
        parts.append(f"Index: {describe_index_name(index, names.get(index))}")
    parts.append(f"Cost: {format_cost(answer.get('cost'))}")
    return " · ".join(parts)


def describe_search_result(result: dict) -> str:
    """Return Markdown saying how many kept answers matched the search, out of how many searched."""
    text = escape_markdown(result["text"])
    searched = result["searched"]
    kept = f"Searched {searched} kept answer{'' if searched == 1 else 's'}."
    count = len(result["answers"])
    if not count:
        return f"No previous answer matches **{text}**. {kept}"
    if count == 1:
        note = f"1 previous answer matches **{text}**. {kept}"
    else:
        note = f"{count} previous answers match **{text}**, best match first. {kept}"
    if count >= saved_answers.MAX_RESULTS:
        note += f" Only the best {saved_answers.MAX_RESULTS} are shown."
    return note


def search_previous_answers(text: str) -> None:
    """Search the kept answers, and keep what was found, or why nothing could be, for the page to show."""
    st.session_state.answer_search_to_delete = None
    text = text.strip()
    if not text:
        st.session_state.answer_search_found = {"note": ANSWER_SEARCH_EMPTY_NOTE}
        return
    try:
        st.session_state.answer_search_found = saved_answers.search(bootstrap.INDEX_DIR, text)
    except ValueError:
        # PaperQA's search raises this when the words do not make a search it can read.
        st.session_state.answer_search_found = {"note": ANSWER_SEARCH_UNREADABLE_NOTE}
    except Exception as exc:
        st.session_state.answer_search_found = {"error": f"{type(exc).__name__}: {exc}"}


def describe_answer_delete(question: str, shared: int | None) -> str:
    """Return the warning shown before a kept answer is deleted, with the answers that go with it.

    PaperQA keeps answers with the same text in one stored file, so they go together. `shared` is how many
    other answers share the file, or None if that could not be checked.
    """
    warning = f"Delete the answer to “{escape_markdown(question)}” for good? This cannot be undone."
    if shared is None:
        return (
            f"{warning} Could not check whether other kept answers have exactly the same text. "
            "Any that do share its stored file in PaperQA and are deleted with it."
        )
    if shared == 1:
        return (
            f"{warning} Another kept answer has exactly the same text, and PaperQA keeps the two in one "
            "stored file, so deleting this answer deletes that one too."
        )
    if shared > 1:
        return (
            f"{warning} {shared} other kept answers have exactly the same text, and PaperQA keeps them all in "
            "one stored file, so deleting this answer deletes those too."
        )
    return warning


def answer_sharing(answer_id: str) -> int | None:
    """Return how many other kept answers share this one's stored file, or None if that cannot be read."""
    try:
        return saved_answers.count_sharing(bootstrap.INDEX_DIR, answer_id)
    except Exception:
        return None


def delete_found_answer(answer: dict, text: str) -> None:
    """Delete one kept answer, then search again, so the results and the count show what is kept now."""
    error, left_behind = saved_answers.delete_answer(bootstrap.INDEX_DIR, answer["id"])
    search_previous_answers(text)
    deleted = f"Deleted the answer to “{escape_markdown(answer['question'])}”."
    if error:
        notice = ("error", f"{ANSWER_DELETE_FAILED_NOTE} {escape_markdown(error)}")
    elif left_behind:
        notice = ("warning", f"{deleted} {ANSWER_DELETE_LEFT_NOTE} {escape_markdown(left_behind)}")
    else:
        notice = ("success", deleted)
    st.session_state.answer_search_notice = notice
    st.rerun()


def render_found_answer_delete(answer: dict, text: str) -> None:
    """Offer to delete a found answer, asking once more before it goes."""
    answer_id = answer["id"]
    if st.session_state.get("answer_search_to_delete") != answer_id:
        if st.button(ANSWER_DELETE_LABEL, key=f"answer_search_delete_{answer_id}"):
            st.session_state.answer_search_to_delete = answer_id
            st.rerun()
        return
    st.warning(describe_answer_delete(answer["question"], answer_sharing(answer_id)))
    if st.button(ANSWER_DELETE_CONFIRM, key=f"answer_search_delete_confirm_{answer_id}"):
        delete_found_answer(answer, text)
    if st.button(ANSWER_DELETE_CANCEL, key=f"answer_search_delete_cancel_{answer_id}"):
        st.session_state.answer_search_to_delete = None
        st.rerun()


def render_found_answer(answer: dict, names: dict, text: str) -> None:
    """Show one kept answer as it was shown under the question, with its question and when it was asked.

    `text` is what the search looked for, so the search can run again once the answer is deleted.
    """
    with st.container(border=True):
        st.markdown(f"**{escape_markdown(answer['question'])}**")
        st.caption(describe_found_answer(answer, names))
        st.markdown(escape_dollars(answer["content"]))
        render_source_passages(answer["contexts"], key=f"found_{answer['id']}")
        render_answer_settings(answer["settings"])
        if not answer.get("asked_at"):
            st.caption(NO_ANSWER_DETAILS_NOTE)
        render_found_answer_delete(answer, text)


def render_search_results(found: dict) -> None:
    """Show the answers the last search found, or why there are none, with a button to put them away.

    What the last delete did is shown first, once.
    """
    with st.container(border=True):
        notice = st.session_state.pop("answer_search_notice", None)
        if notice:
            kind, message = notice
            {"error": st.error, "warning": st.warning}.get(kind, st.success)(message)
        if "error" in found:
            st.error(f"{ANSWER_SEARCH_FAILED_NOTE} {escape_markdown(found['error'])}")
        elif "note" in found:
            st.caption(found["note"])
        else:
            st.markdown(describe_search_result(found))
            names = index_names.load(bootstrap.INDEX_DIR)
            for answer in found["answers"]:
                render_found_answer(answer, names, found["text"])
        if st.button(ANSWER_SEARCH_CLEAR_LABEL, key="answer_search_clear"):
            st.session_state.answer_search_found = None
            st.session_state.answer_search_to_delete = None
            st.rerun()


def render_answer_search() -> None:
    """Show the search box for previous answers and, below it, what the last search found.

    The results sit outside the box's expander, because each answer has expanders of its own.
    """
    with st.expander(ANSWER_SEARCH_TITLE):
        st.caption(ANSWER_SEARCH_NOTE)
        with st.form("answer_search_form", border=False):
            text = st.text_input(ANSWER_SEARCH_LABEL, key="answer_search_text", help=ANSWER_SEARCH_HELP)
            if st.form_submit_button(ANSWER_SEARCH_BUTTON):
                search_previous_answers(text)
    found = st.session_state.get("answer_search_found")
    if found:
        render_search_results(found)


class QueryFailedError(RuntimeError):
    """A question that failed, with what it spent before failing."""

    def __init__(self, message: str, cost: float = 0.0):
        super().__init__(message)
        self.cost = cost


class NoIndexError(RuntimeError):
    """A question that was not run, at no cost, because there is no index for the settings in use."""


class EveryPdfFailedError(RuntimeError):
    """A question that was not run, at no cost, because every PDF in the index failed to index."""


def run_query_subprocess(
    question: str, one_off: dict | None = None
) -> tuple[str, float, list[dict], dict | None, str | None]:
    """Run one question in its own process, with any settings changed for this question only.

    The process is usually the spare one the page started earlier, which has already loaded PaperQA.
    The last value says why the answer could not be kept for searching later, or is None when it was.
    """
    result = query_client.run(question, one_off)
    if result.returncode != 0 and not result.stdout.strip():
        raise RuntimeError(result.stderr.strip() or "Query subprocess failed.")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Invalid query response.") from exc
    if query_client.found_no_index(payload):
        raise NoIndexError(payload["error"])
    if query_client.found_every_pdf_failed(payload):
        raise EveryPdfFailedError(payload["error"])
    if not payload.get("ok"):
        raise QueryFailedError(
            f"{payload.get('error_type', 'Error')}: {payload.get('error', 'Unknown error')}",
            cost=payload.get("cost") or 0.0,
        )
    return (
        payload["answer"],
        payload["cost"],
        payload.get("contexts", []),
        payload.get("settings"),
        payload.get("save_error"),
    )


@st.cache_resource
def get_persistent_app_state() -> dict:
    return {
        "history": [],
        "total_cost": 0.0,
        "query_count": 0,
    }


def sync_persistent_state(app_state: dict) -> None:
    app_state["history"] = deepcopy(st.session_state.history)
    app_state["total_cost"] = st.session_state.total_cost
    app_state["query_count"] = st.session_state.query_count


def escape_dollars(text: str) -> str:
    """Stop Streamlit Markdown reading text between two dollar signs as a maths formula.

    A dollar sign that is already escaped is left alone, so text kept escaped by an earlier version is not escaped twice.
    So is one in code formatting on a single line, such as a path, where the backslash would show.
    """
    code = r"(?<![\\`])(`+)(?!`)[^\n]*?(?<!`)\1(?!`)"
    return re.sub(rf"{code}|(?<!\\)\$", lambda match: match[0] if match[1] else r"\$", text)


def render_exhaustive_report(report_path: str) -> None:
    path = Path(report_path)
    if not path.exists():
        st.warning(f"Report not found: {path}")
        return
    report = path.read_text(encoding="utf-8")
    st.download_button("Download report", report, file_name="exhaustive-report.md", key=f"report_{path.parent.name}")
    with st.expander("Show full report"):
        # The report escapes text from PDFs and the model; only its own collapsible sections are HTML.
        st.markdown(escape_dollars(report), unsafe_allow_html=True)


def plan_exhaustive_question(question: str) -> None:
    with st.spinner("Checking which papers can be searched..."):
        try:
            plan = exhaustive_client.request_plan(question)
        except RuntimeError as exc:
            st.error(f"Could not plan the search: {exc}")
            return
    st.session_state.exhaustive_pending = {"question": question, "plan": plan}
    st.rerun()


def start_exhaustive_run(pending: dict, app_state: dict) -> None:
    output_dir = exhaustive_client.new_run_dir()
    process = exhaustive_client.start_run(pending["question"], output_dir)
    st.session_state.exhaustive_run = {
        "question": pending["question"],
        "output_dir": str(output_dir),
        "process": process,
        "paper_count": pending["plan"]["paper_count"],
    }
    st.session_state.exhaustive_pending = None
    st.session_state.history.append({"role": "user", "content": pending["question"]})
    sync_persistent_state(app_state)
    st.rerun()


def render_exhaustive_pending(pending: dict, app_state: dict) -> None:
    plan = pending["plan"]
    with st.chat_message("assistant"):
        st.markdown(escape_dollars(f"**Exhaustive search:** {pending['question']}"))
        st.markdown(escape_dollars("\n".join(f"- {line}" for line in exhaustive_client.describe_plan(plan))))
        if not exhaustive_client.can_run(plan):
            st.error(exhaustive_client.NOTHING_TO_SEARCH_MESSAGE)
            if st.button("Dismiss", key="dismiss_exhaustive"):
                st.session_state.exhaustive_pending = None
                st.rerun()
            return
        label = EXHAUSTIVE_RUN_FREE_LABEL if plan.get("local") else EXHAUSTIVE_RUN_LABEL
        if st.button(label, key="confirm_exhaustive"):
            start_exhaustive_run(pending, app_state)
            return
        if st.button("Cancel", key="cancel_exhaustive"):
            st.session_state.exhaustive_pending = None
            st.rerun()


def finish_exhaustive_run(run: dict, app_state: dict) -> None:
    output_dir = Path(run["output_dir"])
    summary = exhaustive_client.read_summary(output_dir)
    item = {"role": "assistant", "id": len(st.session_state.history), "contexts": []}
    if summary is None:
        item |= {
            "content": exhaustive_client.describe_crash(output_dir, markdown=True),
            "cost": exhaustive_client.read_saved_cost(output_dir),
        }
    else:
        item |= {
            "content": "\n\n".join(exhaustive_client.describe_result(summary, output_dir, markdown=True)),
            "cost": summary["cost_usd"],
            "report_path": str(output_dir / "report.md"),
        }
    st.session_state.history.append(item)
    st.session_state.total_cost += item["cost"]
    st.session_state.query_count += 1
    st.session_state.exhaustive_run = None
    sync_persistent_state(app_state)
    st.rerun()


@st.fragment(run_every=PROGRESS_POLL_SECONDS)
def render_exhaustive_run(run: dict, app_state: dict) -> None:
    # A fragment refreshes alone, so the page finishes and old content such as the Run button clears.
    if run["process"].poll() is not None:
        finish_exhaustive_run(run, app_state)
        return
    finished = exhaustive_client.count_finished_papers(Path(run["output_dir"]))
    total = run["paper_count"]
    with st.chat_message("assistant"):
        st.progress(min(finished / max(total, 1), 1.0), text=f"{finished} of {total} papers finished")


def describe_unindexed(count: int) -> str:
    """Say that some PDFs in the folder are not in the index yet, so questions miss them."""
    if count == 1:
        return (
            "1 PDF in the PDF folder is not in the index yet, so questions do not search it. "
            f"Click **{REBUILD_LABEL}** to add it."
        )
    return (
        f"{count} PDFs in the PDF folder are not in the index yet, so questions do not search them. "
        f"Click **{REBUILD_LABEL}** to add them."
    )


def describe_out_of_scope(count: int) -> str:
    """Say that the index holds PDFs that are no longer in scope, which questions still search until a rebuild."""
    if count == 1:
        return (
            "1 PDF in the index is no longer in scope, but questions still search it until the index is rebuilt. "
            f"Click **{REBUILD_LABEL}** to remove it."
        )
    return (
        f"{count} PDFs in the index are no longer in scope, but questions still search them until the index is "
        f"rebuilt. Click **{REBUILD_LABEL}** to remove them."
    )


def select_index_status(
    indexed_count: int,
    manifest_count: int,
    unindexed_count: int,
    out_of_scope_count: int = 0,
    missing_folder: str | None = None,
    nothing_in_scope: bool = False,
) -> list[tuple[str, str]]:
    """Return the index banner as (level, message) pairs; a manifest count of 0 means no manifest.

    Questions search the index as it is and never add or remove PDFs themselves, so the banner says when a
    rebuild is needed first: when there is no index, when the PDF folder has PDFs the index does not list yet,
    or when the index holds PDFs that are no longer in scope. missing_folder is the message for a PDF folder that
    cannot be found, or that has no PDFs while no paper list is in use; it takes the place of "Index not found",
    since a rebuild would do nothing. nothing_in_scope means the paper list names no PDF that is in the folder;
    describe_missing_listed says so instead.
    """
    use_manifest_scope = manifest_count > 0 or nothing_in_scope
    folder_status = [("error", escape_markdown(missing_folder))] if missing_folder else []
    if indexed_count == 0 and (missing_folder or nothing_in_scope):
        return folder_status
    if indexed_count == 0:
        scope = f" for {manifest_count} manifest PDFs" if use_manifest_scope else ""
        status = [
            (
                "warning",
                f"Index not found. Questions search only the index, so click **{REBUILD_LABEL}** to build it"
                f"{scope} before asking one. It may take a long time.",
            )
        ]
        if not use_manifest_scope:
            status.append(("info", "No paper list is in use, so all PDFs in the PDF folder are in scope."))
        return status
    if use_manifest_scope:
        status = [("caption", f"Index available for {indexed_count} manifest PDFs.")]
    else:
        status = [("caption", f"Index available for {indexed_count} PDFs in the PDF folder.")]
    if unindexed_count:
        status.append(("warning", describe_unindexed(unindexed_count)))
    if out_of_scope_count:
        status.append(("warning", describe_out_of_scope(out_of_scope_count)))
    return status + folder_status


def describe_missing_listed(missing_count: int, present_count: int) -> tuple[str, str]:
    """Return the level and message for paper list rows whose PDF is not in the PDF folder.

    present_count is how many rows do have one. With none, a rebuild would index nothing and remove every PDF the
    index holds, so it is an error and the page offers no rebuild.
    """
    if not present_count:
        return "error", (
            f"{rebuild_client.describe_none_listed(missing_count)} in the PDF folder, so there is nothing to index "
            f"and no rebuild is offered. {rebuild_client.MISSING_LISTED_FIX}"
        )
    rows, they_are = ("1 row", "it is") if missing_count == 1 else (f"{missing_count} rows", "they are")
    has = "has" if missing_count == 1 else "have"
    return "warning", (
        f"{rows} in the paper list {has} no PDF in the PDF folder, so {they_are} left out. "
        f"{rebuild_client.MISSING_LISTED_FIX}"
    )


def render_missing_listed(missing: list[str], present_count: int) -> None:
    """Say how many paper list rows have no PDF in the folder, and list them."""
    if not missing:
        return
    render_index_status([describe_missing_listed(len(missing), present_count)])
    with st.expander("Show paper list rows without a PDF"):
        st.code("\n".join(missing))


def render_index_status(status: list[tuple[str, str]]) -> None:
    for level, message in status:
        getattr(st, level)(message)


def escape_markdown(text: str) -> str:
    """Return text that Streamlit's Markdown shows as typed, such as a name the user gave an index."""
    return "".join(f"\\{char}" if char in MARKDOWN_SPECIAL_CHARACTERS else char for char in text)


def describe_index_name(folder_name: str, friendly_name: str | None = None) -> str:
    """Return Markdown naming an index: its friendly name with the folder after it, or the folder alone."""
    if friendly_name:
        return f"**{escape_markdown(friendly_name)}** (`{folder_name}`)"
    return f"`{folder_name}`"


def describe_active_index(
    active_index_dir: Path,
    manifest_path: Path,
    manifest_count: int,
    paper_dir: Path,
    friendly_name: str | None = None,
    missing_count: int = 0,
) -> dict[str, str | None]:
    """Describe the index the query path uses.

    manifest_count is how many PDFs the paper list names that are in the folder, and missing_count how many are
    not; both are 0 when no paper list is in use. "name" is the friendly name the user gave the index, or None;
    "folder_name" is PaperQA's own name for it.
    """
    use_manifest_scope = manifest_count > 0 or missing_count > 0
    paper_list = f"{manifest_count} PDF" if manifest_count == 1 else f"{manifest_count} PDFs"
    if missing_count:
        paper_list += ", 1 row without a PDF" if missing_count == 1 else f", {missing_count} rows without a PDF"
    return {
        "name": friendly_name,
        "folder_name": active_index_dir.name,
        "folder": str(active_index_dir),
        "paper_list": (
            f"`{manifest_path.name}` ({paper_list})"
            if use_manifest_scope
            else "none, so all PDFs in the PDF folder are in scope"
        ),
        "paper_list_path": str(manifest_path) if use_manifest_scope else None,
        "paper_dir": str(paper_dir),
    }


def describe_index_changes(changes: dict) -> str:
    """Return the warning for library and index settings that changed since the last index was built.

    changes comes from index_record.find_changes, with "name" added when the old index has a friendly name.
    """
    parts = [
        "**Your library and index settings no longer match the index.** They have changed since the index "
        f"{describe_index_name(changes['index'], changes.get('name'))} was built, so the app is now looking for an "
        "index built with the new settings, and there is none yet."
    ]
    if changes["settings"]:
        parts.append(
            "\n".join(f"- {item['label']}: was `{item['was']}`, now `{item['now']}`" for item in changes["settings"])
        )
    parts.append(INDEX_CHANGES_NOTE)
    return "\n\n".join(parts)


def render_index_changes(changes: dict | None) -> None:
    if changes:
        st.warning(describe_index_changes(changes))


def render_index_banner(changes: dict | None, status: list[tuple[str, str]], rebuilding: bool) -> None:
    """Draw the warnings and counts at the top of the page, unless a rebuild is running.

    They are worked out when the page loads and only the rebuild's progress refreshes, so during a rebuild they
    would contradict it. The page is drawn again when the rebuild finishes, which brings them back up to date.
    """
    if rebuilding:
        return
    render_index_changes(changes)
    render_index_status(status)


def save_index_name(active_index_dir: Path, name: str) -> None:
    """Save the name typed for the active index and draw the page again, or say why it was not saved."""
    try:
        index_names.save_name(active_index_dir, name)
    except ValueError as exc:
        # The message repeats the typed name, which must show as typed.
        st.error(escape_markdown(str(exc)))
        return
    except OSError as exc:
        st.error(f"{INDEX_NAME_SAVE_FAILED_NOTICE} {escape_markdown(str(exc))}")
        return
    st.session_state.index_name_notice = INDEX_NAME_SAVED_NOTICE if name.strip() else INDEX_NAME_REMOVED_NOTICE
    st.rerun()


def render_active_index(details: dict[str, str | None]) -> None:
    """Show which index is in use, by its friendly name when it has one, with its folder and a name box in details."""
    shown_name = f"**{escape_markdown(details['name'])}**" if details["name"] else f"`{details['folder_name']}`"
    st.caption(f"Active index: {shown_name} · Paper list: {details['paper_list']}")
    with st.expander("Active index details"):
        notice = st.session_state.pop("index_name_notice", None)
        if notice:
            st.success(notice)
        st.markdown(f"**Index folder:** `{details['folder']}`")
        if details["paper_list_path"]:
            st.markdown(f"**Paper list:** `{details['paper_list_path']}`")
        st.markdown(f"**PDF folder:** `{details['paper_dir']}`")
        with st.form("index_name_form"):
            # Keyed by folder, so a box drawn for one index never carries its name over to another.
            typed = st.text_input(
                INDEX_NAME_LABEL,
                value=details["name"] or "",
                key=f"index_name_{details['folder_name']}",
                max_chars=index_names.MAX_LENGTH,
                help=INDEX_NAME_HELP,
            )
            submitted = st.form_submit_button(INDEX_NAME_SAVE_LABEL)
        if submitted:
            save_index_name(Path(details["folder"]), typed)


def index_needs_rebuild(
    indexed_count: int,
    manifest_count: int,
    failed_files: list[str],
    unindexed_count: int = 0,
    out_of_scope_count: int = 0,
) -> bool:
    """Return whether the page can tell that the index is out of date; a manifest count of 0 means no manifest.

    An empty index covers changed index settings too, because PaperQA then looks for a new, empty index.
    unindexed_count counts PDFs in the folder that the index does not list yet, and out_of_scope_count the PDFs
    it holds that are no longer in scope. The page cannot tell that a PDF already indexed was changed, so the
    sidebar always offers a rebuild.
    """
    return (
        indexed_count == 0
        or indexed_count < manifest_count
        or bool(failed_files)
        or unindexed_count > 0
        or out_of_scope_count > 0
    )


def describe_rebuild_plan(
    active_index_dir: Path,
    pdf_count: int,
    indexed_count: int,
    estimate: rebuild_estimate.RebuildEstimate,
    friendly_name: str | None = None,
) -> list[str]:
    """Describe what a rebuild will do and roughly what it costs, so the user can decide whether to start it."""
    scope = f"PDFs in scope: {pdf_count}"
    if indexed_count:
        scope += f". {indexed_count} are already in this index and are not indexed again"
    lines = [
        scope,
        f"Index: {describe_index_name(active_index_dir.name, friendly_name)}, built with the library and index "
        "settings saved in the sidebar",
        *rebuild_estimate.describe(estimate),
        REBUILD_TIME_NOTE,
    ]
    return lines


def get_rebuild_estimate(settings, active_index_dir: Path) -> rebuild_estimate.RebuildEstimate:
    """Return the rough cost and time of indexing the PDFs this index does not hold yet. Makes no paid calls.

    It is worked out once for each confirm step and index, since reading the PDFs takes a couple of seconds.
    """
    kept = st.session_state.get(REBUILD_ESTIMATE_STATE)
    if kept and kept[0] == str(active_index_dir):
        return kept[1]
    estimate = rebuild_estimate.estimate_files(
        settings,
        bootstrap.PAPER_DIR,
        bootstrap.get_files_to_index(active_index_dir),
        local=bool(local_llm.load_config()),
        in_scope=bootstrap.get_files_in_scope(bootstrap.PAPER_DIR),
    )
    st.session_state[REBUILD_ESTIMATE_STATE] = (str(active_index_dir), estimate)
    return estimate


def end_rebuild_pending() -> None:
    st.session_state.rebuild_pending = False
    st.session_state.pop(REBUILD_ESTIMATE_STATE, None)


def request_rebuild() -> None:
    """Ask the user to confirm a rebuild. Nothing starts here."""
    st.session_state.rebuild_pending = True
    # The PDFs may have changed since an earlier confirm step.
    st.session_state.pop(REBUILD_ESTIMATE_STATE, None)
    st.rerun()


def render_identical_pdfs(identical: identical_pdfs.IdenticalPdfs | None, paper_list: bool) -> None:
    """Warn about the PDFs that are copies of one another, and list them. Draws nothing when there are none."""
    if not identical:
        return
    copies = identical_pdfs.describe_copies(identical, paper_list)
    if copies:
        (st.warning if identical.paid else st.info)(copies)
        count = len(identical.groups)
        with st.expander(f"Show the identical PDFs ({count} {'group' if count == 1 else 'groups'})"):
            for number, group in enumerate(identical.groups, start=1):
                st.markdown(f"**Group {number}**")
                for label, files in (
                    (identical_pdfs.TO_INDEX_LABEL, group.to_index),
                    (identical_pdfs.INDEXED_LABEL, group.indexed),
                ):
                    if files:
                        st.caption(label)
                        st.code("\n".join(identical_pdfs.shown_paths(files)), language=None)
    not_compared = identical_pdfs.describe_not_compared(identical)
    if not_compared:
        st.caption(not_compared)


def render_rebuild_pending(settings, active_index_dir: Path, manifest_count: int, indexed_count: int) -> None:
    """Show what the rebuild involves and start it only when the user confirms."""
    pdf_count = manifest_count or rebuild_client.count_pdfs(bootstrap.PAPER_DIR, bootstrap.saved_scope()[1])
    st.markdown(f"**{REBUILD_LABEL}**")
    estimate = get_rebuild_estimate(settings, active_index_dir)
    plan = describe_rebuild_plan(
        active_index_dir,
        pdf_count,
        indexed_count,
        estimate,
        index_names.get_name(active_index_dir),
    )
    plan.append(openai_use.describe_rebuild(settings))
    st.markdown("\n".join(f"- {line}" for line in plan))
    render_identical_pdfs(estimate.identical, paper_list=bool(bootstrap.get_allowed_paths()))
    if st.button(REBUILD_CONFIRM_LABEL if estimate.paid else REBUILD_CONFIRM_FREE_LABEL, key="rebuild_confirm"):
        rebuild_client.start(active_index_dir, pdf_count)
        end_rebuild_pending()
        st.rerun()
        return
    if st.button("Cancel", key="rebuild_cancel"):
        end_rebuild_pending()
        st.rerun()


@st.fragment(run_every=PROGRESS_POLL_SECONDS)
def render_rebuild_run() -> None:
    """Show how far the rebuild has got, and draw the whole page again once it has finished."""
    run = rebuild_client.get_run()
    # No run means another browser session already saw it finish.
    if run is None or rebuild_client.collect_result():
        st.rerun()
        return
    # PaperQA saves the index's file list after each PDF, whether it was indexed or failed. A PDF that disappeared
    # is in neither, so the rebuild names it in a list of its own.
    done = rebuild_client.note_progress(
        run,
        bootstrap.get_indexed_doc_count(index_dir=run["index_dir"])
        + len(bootstrap.get_failed_files(index_dir=run["index_dir"]))
        + len(rebuild_client.read_skipped(rebuild_client.skipped_path(run["index_dir"]))),
    )
    st.info(REBUILD_RUNNING_NOTE)
    st.progress(rebuild_client.progress_fraction(run, done), text=rebuild_client.describe_progress(run, done))
    st.caption(f"Details are written to `{run['log_path']}`.")
    if st.button(
        REBUILD_STOP_LABEL,
        key="rebuild_stop",
        help=REBUILD_STOP_HELP,
        disabled=rebuild_client.is_stopping(run),
    ):
        rebuild_client.request_stop(run)
    if rebuild_client.is_stopping(run):
        st.warning(REBUILD_STOPPING_NOTE)
    else:
        st.caption(REBUILD_STOP_NOTE)


def render_rebuild_result(result: dict | None) -> None:
    """Say how the last rebuild ended, with the end of its log."""
    if not result:
        return
    index = result.get("index")
    skipped = result.get("skipped") or []
    if result.get("stopped") and index and index["usable"] and not index["indexed"]:
        st.success(REBUILD_STOPPED_EMPTY_NOTICE)
    elif result.get("stopped") and index and index["usable"]:
        st.success(REBUILD_STOPPED_USABLE_NOTICE.format(count=index["indexed"]))
    elif result.get("stopped"):
        st.error(f"{REBUILD_STOPPED_UNUSABLE_NOTICE} See `{result['log_path']}`.")
    elif result.get("folder_missing"):
        st.error(REBUILD_NO_FOLDER_NOTICE)
    elif result.get("no_pdfs"):
        st.error(REBUILD_NO_PDFS_NOTICE)
    elif result.get("pdfs_gone"):
        st.error(f"{rebuild_client.describe_pdfs_gone(len(skipped))} {REBUILD_NOTHING_CHANGED_NOTE}")
    elif result["ok"]:
        st.success(REBUILD_FINISHED_NOTICE)
    else:
        if result.get("folder_gone"):
            st.error(REBUILD_FOLDER_GONE_NOTICE)
        else:
            st.error(f"{REBUILD_FAILED_NOTICE} See `{result['log_path']}`.")
        # A PDF that disappeared cannot be indexed by rebuilding again.
        total = result.get("pdf_count", 0) - len(skipped)
        left = total - index["indexed"] if index else 0
        if index and index["usable"] and left > 0:
            st.info(REBUILD_INDEX_STATE_LEFT.format(count=index["indexed"], total=total, left=left))
        elif index and index["usable"]:
            st.info(REBUILD_INDEX_STATE_USABLE.format(count=index["indexed"]))
        elif index:
            st.error(REBUILD_INDEX_STATE_UNUSABLE)
    # Without its folder the rebuild did not start, so it skipped nothing.
    if skipped and not result.get("folder_missing"):
        if not result.get("pdfs_gone"):
            st.warning(rebuild_client.describe_skipped(len(skipped)))
        with st.expander(REBUILD_SKIPPED_TITLE):
            st.code("\n".join(skipped))
    # A stopped or failed rebuild still paid for the PDFs it started.
    if result.get("cost"):
        st.markdown(rebuild_client.describe_cost(result["cost"]))
        if result.get("comparison"):
            st.markdown(rebuild_client.format_comparison(result["cost"], result["comparison"]))
    elif not any(result.get(key) for key in ("folder_missing", "no_pdfs", "pdfs_gone")):
        st.caption(REBUILD_COST_MISSING_NOTE)
    if result["lines"]:
        with st.expander(REBUILD_LOG_TITLE):
            st.code("\n".join(result["lines"]))


def render_kept_rebuild_result(active_index_dir: Path) -> None:
    """Show how this library's last rebuild ended until the user dismisses it or a new rebuild starts."""
    result = rebuild_client.get_result(active_index_dir)
    if not result:
        return
    started = result["started"]
    st.caption(f"Rebuild started on {started.day} {started:%B %Y} at {started:%H:%M}.")
    index_dir = result["index_dir"]
    if index_dir != active_index_dir:
        name = describe_index_name(index_dir.name, index_names.get_name(index_dir))
        st.info(REBUILD_OTHER_INDEX_NOTE.format(index=name))
    render_rebuild_result(result)
    # Keyed by the rebuild, so a click in a tab still showing an earlier result cannot dismiss a later one unseen.
    if st.button(REBUILD_DISMISS_LABEL, key=f"rebuild_dismiss_{started.isoformat()}", help=REBUILD_DISMISS_HELP):
        rebuild_client.dismiss_result(result)
        st.rerun()


def render_rebuild(
    settings, active_index_dir: Path, manifest_count: int, indexed_count: int, out_of_date: bool, busy: bool
) -> None:
    """Show the rebuild's result, progress or confirm step, or offer a rebuild when the index is out of date."""
    render_kept_rebuild_result(active_index_dir)
    if rebuild_client.get_run():
        render_rebuild_run()
    elif st.session_state.get("rebuild_pending"):
        render_rebuild_pending(settings, active_index_dir, manifest_count, indexed_count)
    elif out_of_date and not busy and st.button(REBUILD_LABEL, key="rebuild_offer_main", help=REBUILD_HELP):
        request_rebuild()


def render_failed_files(failed_files: list[str]) -> None:
    if not failed_files:
        return
    st.error(f"{len(failed_files)} PDF(s) failed to index.")
    with st.expander(FAILED_FILES_LABEL):
        for file_location in failed_files:
            st.code(file_location)


def init_session_state(app_state: dict) -> None:
    """Start a new browser session from the saved state, leaving a session that already has values alone."""
    if "history" not in st.session_state:
        st.session_state.history = deepcopy(app_state["history"])
    if "total_cost" not in st.session_state:
        st.session_state.total_cost = app_state["total_cost"]
    if "query_count" not in st.session_state:
        st.session_state.query_count = app_state["query_count"]


def setting_widget_key(setting_key: str) -> str:
    """Return a sidebar control's key, which changes each time the saved settings go back to the defaults."""
    return f"setting_{setting_key}_{st.session_state.get('answer_settings_round', 0)}"


def draw_whole_number(setting: settings_groups.Setting, current: int, high: int, key: str, **callback) -> int:
    """Draw a number box for a setting, starting at the current value brought inside its limits.

    The key keeps it the same widget when its starting value changes, so quick clicks are not lost.
    Streamlit puts the box back to its starting value if the number in it goes above a lowered maximum.
    callback is Streamlit's on_change and args, for a box that is not checked for a change after it is drawn.
    """
    low = setting.check.low
    return st.number_input(
        setting.label,
        min_value=low,
        max_value=high,
        value=min(max(current, low), high),
        step=1,
        help=setting.help,
        key=key,
        **callback,
    )


def save_preset_value(key: str, value: object) -> None:
    """Save a value the quality preset covers, then draw the page again.

    The preset control above was drawn from the settings before this change, so it would show the old
    preset name until the next click.
    """
    saved_settings.save_value(key, value)
    st.rerun()


def pick_whole_number(setting: settings_groups.Setting, current: int, high: int) -> int:
    """Draw a number box for a setting, and save the chosen number when it differs from the one in use."""
    chosen = draw_whole_number(setting, current, high, setting_widget_key(setting.key))
    if chosen != current:
        save_preset_value(setting.key, chosen)
    return chosen


def describe_sources_limit(choice: int, gathered: int) -> str:
    """Say that fewer sources than the user chose will be used, and when the choice comes back."""
    passages = "1 passage is" if gathered == 1 else f"{gathered} passages are"
    return SOURCES_LIMITED_NOTE.format(limit=gathered, passages=passages, choice=choice)


def sources_widget_key(base_key: str, shown: int) -> str:
    """Return the sources box's key, which changes when the box holds another number than it should show.

    The user's own changes are kept before the page is drawn, so a different number means the limit, or the
    choice itself, changed elsewhere. The box then starts again under a new key. Otherwise the key stays the
    same, so quick clicks are not lost.
    """
    count_key = f"{base_key}_count"
    count = st.session_state.get(count_key, 0)
    key = f"{base_key}_{count}" if count else base_key
    if st.session_state.get(key, shown) == shown:
        return key
    st.session_state[count_key] = count + 1
    return f"{base_key}_{count + 1}"


def draw_sources(setting: settings_groups.Setting, choice: int, gathered: int, base_key: str, keep: Callable) -> int:
    """Draw the sources box, limited to the passages gathered, and return the number of sources to use.

    A number the user puts in the box is passed on by calling keep with the box's key, before the page is
    drawn again. The limited number is never kept, so the choice comes back when the passages go up again.
    """
    # PaperQA cannot cite more passages than it gathered.
    high = min(setting.check.high, gathered)
    key = sources_widget_key(base_key, min(max(choice, setting.check.low), high))
    return draw_whole_number(setting, choice, high, key, on_change=keep, args=(key,))


def save_sources(key: str) -> None:
    """Save the number the user put in the sidebar's sources box."""
    saved_settings.save_value("answer_max_sources", st.session_state[key])


def quality_preset_widget_key(current: str) -> str:
    """Return the quality preset control's key, which also changes with the preset in use.

    Changing a number or the answer length turns the preset in use into Custom. The browser would keep
    showing the preset picked before, and that old pick would be taken as a new one and undo the change,
    so the control is drawn again under a new key, starting at the preset in use.
    """
    return f"{setting_widget_key('quality_preset')}_{current}"


def render_quality_preset(settings) -> None:
    """Let the user pick a quality preset, and say what it does or that the settings are their own mix.

    Picking one saves it and forgets any saved number or answer length it covers, so the preset's own
    values are used. Those controls were drawn from the old values, so they get new keys and the page is
    drawn again.
    """
    setting = settings_groups.get_setting("quality_preset")
    current = setting.read(settings)
    chosen = draw_named_choice(setting, current, quality_preset_widget_key(current))
    if chosen != current:
        saved_settings.save_value(setting.key, chosen)
        saved_settings.forget(quality_presets.KEYS_WITH_CONTROLS)
        st.session_state.answer_settings_round = st.session_state.get("answer_settings_round", 0) + 1
        st.rerun()
    if chosen != quality_presets.NO_PRESET:
        st.caption(quality_presets.get_preset(chosen).description)
        return
    started_from = saved_settings.load().get(setting.key)
    st.caption(CHANGED_PRESET_NOTE.format(name=started_from) if started_from else NO_PRESET_NOTE)


def render_source_settings(settings) -> None:
    """Let the user choose how many passages are gathered and how many the answer may cite.

    The numbers start at the values the next question will use. A changed number is saved at once, so the
    query process picks it up when it builds its settings. Sources limited by the passages are not saved as
    a change.
    """
    gathered_setting, sources_setting = (settings_groups.get_setting(key) for key in SOURCE_SETTING_KEYS)
    gathered = pick_whole_number(gathered_setting, gathered_setting.read(settings), gathered_setting.check.high)
    current = sources_setting.read(settings)
    choice = min(max(current, sources_setting.check.low), sources_setting.check.high)
    draw_sources(sources_setting, choice, gathered, setting_widget_key(sources_setting.key), save_sources)
    if choice != current:
        # Outside what the box offers, as a changed PaperQA default could be.
        save_preset_value(sources_setting.key, choice)
    # One caption either way: an extra one would move the panels below, and Streamlit closes a panel that moves.
    limited = choice > gathered
    st.caption(f"{describe_sources_limit(choice, gathered)} {SOURCE_SETTINGS_NOTE}" if limited else SOURCE_SETTINGS_NOTE)


def describe_answer_length(phrase: str) -> str:
    """Return an answer length as its name and phrase, or just the phrase if it is not one of the choices."""
    name = settings_groups.get_setting("answer_length").check.name_for(phrase)
    return f"{name} ({phrase})" if name else phrase


def draw_answer_length(setting: settings_groups.Setting, current: str, key: str) -> str:
    """Draw the answer length choices, starting at the current length.

    A length that is not one of the choices, such as a changed PaperQA default, is offered as well, so
    drawing the control never changes the setting by itself.
    """
    options = list(setting.check.values)
    if current not in options:
        options.append(current)
    return st.selectbox(
        setting.label,
        options,
        index=options.index(current),
        format_func=describe_answer_length,
        help=setting.help,
        key=key,
    )


def render_answer_length(settings) -> None:
    """Let the user choose how long the answer is asked to be, saving a new choice at once."""
    setting = settings_groups.get_setting("answer_length")
    current = setting.read(settings)
    chosen = draw_answer_length(setting, current, setting_widget_key(setting.key))
    if chosen != current:
        save_preset_value(setting.key, chosen)


def draw_named_choice(setting: settings_groups.Setting, current: str, key: str) -> str:
    """Draw a setting's named choices, such as the answer templates, starting at the one in use.

    A value in use that matches no choice is offered as it is, so drawing the control never changes it.
    """
    options = list(setting.check.values)
    if current not in options:
        options.append(current)
    return st.selectbox(setting.label, options, index=options.index(current), help=setting.help, key=key)


def render_answer_template(settings) -> None:
    """Let the user choose how the answer is laid out, saving a new choice at once, and say what it does."""
    setting = settings_groups.get_setting("answer_template")
    current = setting.read(settings)
    chosen = draw_named_choice(setting, current, setting_widget_key(setting.key))
    if chosen != current:
        saved_settings.save_value(setting.key, chosen)
    if chosen == answer_templates.NO_TEMPLATE:
        st.caption(NO_TEMPLATE_NOTE)
    else:
        st.caption(answer_templates.get_template(chosen).description)


def render_grounding(settings) -> None:
    """Let the user choose how closely answers keep to the passages, saving a new choice at once."""
    setting = settings_groups.get_setting("grounding")
    current = setting.read(settings)
    chosen = draw_named_choice(setting, current, setting_widget_key(setting.key))
    if chosen != current:
        saved_settings.save_value(setting.key, chosen)
    if chosen == grounding_modes.NO_MODE:
        st.caption(NO_MODE_NOTE)
    else:
        st.caption(grounding_modes.get_mode(chosen).description)


def render_pre_prompt(settings) -> None:
    """Let the user type a before-answer prompt, saving changed text at once, and say whether one is on.

    Text that cannot be used is not saved; the reason is shown and the prompt in use stays as it was.
    """
    setting = settings_groups.get_setting("pre_prompt")
    current = settings_groups.current_choice(setting, settings)
    typed = st.text_area(
        setting.label,
        value=current,
        max_chars=prompt_hooks.PRE_PROMPT_CHECK.limit,
        placeholder=prompt_hooks.PRE_PROMPT_EXAMPLE,
        help=setting.help,
        key=setting_widget_key(setting.key),
    )
    # Always drawn, so an error never moves the panels below; see render_settings_reset.
    with st.container():
        # Space around the text is dropped when it is saved, so it is no change.
        if typed.strip() != current:
            try:
                saved_settings.save_value(setting.key, typed)
                current = typed.strip()
            except ValueError as exc:
                st.error(f"{PRE_PROMPT_REFUSED_NOTE} {exc}")
    st.caption(PRE_PROMPT_ON_NOTE if current else PRE_PROMPT_OFF_NOTE)
    st.caption(prompt_hooks.POST_PROMPT_NOTE)


def render_rate_profile(settings) -> None:
    """Let the user choose how fast PaperQA may send requests, saving a new choice at once.

    Limits that match no profile are offered as they are, so drawing the control never changes them.
    """
    setting = settings_groups.get_setting("rate_profile")
    current = setting.read(settings)
    options = list(setting.check.values)
    if current not in options:
        options.append(current)
    chosen = st.selectbox(
        setting.label,
        options,
        index=options.index(current),
        help=setting.help,
        key=setting_widget_key(setting.key),
    )
    if chosen != current:
        saved_settings.save_value(setting.key, chosen)
        current = chosen
    if current == rate_profiles.NO_PROFILE:
        note = NO_PROFILE_NOTE
    else:
        note = rate_profiles.describe_profile(rate_profiles.get_profile(current))
    if local_llm.load_config():
        # In the same caption, because one more element here would move every panel below it, and Streamlit
        # draws a panel that has moved again, closed.
        note = f"{note}\n\n{LOCAL_PROFILE_NOTE}"
    st.caption(note)


def render_settings_reset() -> None:
    """Offer to remove every saved sidebar setting, once at least one is saved."""
    saved = saved_settings.load()
    # The container is drawn even with no button in it, to keep the button's place. Otherwise the panels below
    # would move when the button comes or goes, and Streamlit draws a panel that has moved again, closed.
    with st.container():
        if any(key in saved for key in SAVED_SETTING_KEYS) and st.button(
            SETTINGS_RESET_LABEL, key="answer_settings_reset"
        ):
            saved_settings.forget(SAVED_SETTING_KEYS)
            # The browser keeps the old values in controls it has already drawn, so draw new ones.
            st.session_state.answer_settings_round = st.session_state.get("answer_settings_round", 0) + 1
            st.rerun()


def one_off_widget_key(name: str, usual: object = "") -> str:
    """Return a one-off control's key.

    It changes after each question, so the controls start again switched off, and when the usual value
    changes, so an untouched box never holds on to an old usual value.
    """
    return f"one_off_{name}_{st.session_state.get('one_off_round', 0)}" + (f"_{usual}" if usual != "" else "")


def keep_one_off_sources(key: str, choice_key: str) -> None:
    """Remember the number the user put in the one-off sources box, until the question is asked."""
    st.session_state[choice_key] = st.session_state[key]


def render_one_off_settings(settings) -> dict:
    """Let the user change settings for the next question only; return the changes, by setting key.

    Nothing here is saved. Only values that differ from the usual ones are returned, so the query process
    can mark exactly those as changed for this question.
    """
    with st.expander(ONE_OFF_TITLE):
        st.caption(ONE_OFF_NOTE)
        gathered_setting, sources_setting = (settings_groups.get_setting(key) for key in SOURCE_SETTING_KEYS)
        sources_key = one_off_widget_key("answer_max_sources", sources_setting.read(settings))
        sources_choice_key = f"{sources_key}_choice"
        if not st.toggle(ONE_OFF_TOGGLE_LABEL, key=one_off_widget_key("enabled")):
            # The controls start again from the usual values when they are switched back on.
            st.session_state.pop(sources_choice_key, None)
            return {}
        length_setting = settings_groups.get_setting("answer_length")
        template_setting = settings_groups.get_setting("answer_template")
        grounding_setting = settings_groups.get_setting("grounding")
        usual = {
            setting.key: setting.read(settings)
            for setting in (gathered_setting, sources_setting, length_setting, template_setting, grounding_setting)
        }
        gathered = draw_whole_number(
            gathered_setting,
            usual["evidence_k"],
            gathered_setting.check.high,
            one_off_widget_key("evidence_k", usual["evidence_k"]),
        )
        sources_choice = st.session_state.get(sources_choice_key, usual["answer_max_sources"])
        sources = draw_sources(
            sources_setting,
            sources_choice,
            gathered,
            sources_key,
            lambda key: keep_one_off_sources(key, sources_choice_key),
        )
        if sources_choice > gathered:
            st.caption(describe_sources_limit(sources_choice, gathered))
        length = draw_answer_length(
            length_setting, usual["answer_length"], one_off_widget_key("answer_length", usual["answer_length"])
        )
        template = draw_named_choice(
            template_setting,
            usual["answer_template"],
            one_off_widget_key("answer_template", usual["answer_template"]),
        )
        grounding = draw_named_choice(
            grounding_setting, usual["grounding"], one_off_widget_key("grounding", usual["grounding"])
        )
    chosen = {
        "evidence_k": gathered,
        "answer_max_sources": sources,
        "answer_length": length,
        "answer_template": template,
        "grounding": grounding,
    }
    changed = {key: value for key, value in chosen.items() if value != usual[key]}
    # The usual sources can be limited too, so compare what would be used: with the usual passages, and with
    # these passages if no number of sources were sent.
    usual_sources = usual["answer_max_sources"]
    if sources == min(usual_sources, usual["evidence_k"]) == min(usual_sources, gathered):
        changed.pop("answer_max_sources", None)
    else:
        changed["answer_max_sources"] = sources
    return changed


def render_instant_settings(settings) -> tuple[str, dict]:
    """Show the settings that apply to the next question; return the search mode and any one-off changes."""
    with st.sidebar:
        st.subheader(INSTANT_SETTINGS_TITLE)
        st.caption(INSTANT_SETTINGS_NOTE)
        search_mode = st.radio(
            "Search mode",
            [QUERY_MODE, EXHAUSTIVE_MODE],
            index=0,
            help="Exhaustive checks every paper in scope. It takes minutes, costs more, and asks you to confirm first.",
        )
        render_quality_preset(settings)
        render_source_settings(settings)
        render_answer_length(settings)
        render_answer_template(settings)
        render_grounding(settings)
        render_pre_prompt(settings)
        render_rate_profile(settings)
        render_settings_reset()
        one_off = render_one_off_settings(settings)
    render_local_llm_setup()
    return search_mode, one_off


def index_widget_key(setting_key: str) -> str:
    """Return an index control's key, which changes each time the index settings go back to the defaults."""
    return f"index_setting_{setting_key}_{st.session_state.get('index_settings_round', 0)}"


def draw_index_setting(setting: settings_groups.Setting, settings) -> object:
    """Draw the control for an index setting, starting at the value in use, and return the value left in it.

    The kind of control follows the setting's check: a number box, a list of choices, or a tick box.
    A value in use that the list does not offer is offered as well, so drawing never changes a setting.
    The rebuild badge goes in a caption below the control rather than in its label, because Streamlit
    uses the label text as the control's accessible name and would read the badge out as raw text.
    """
    value = _draw_index_control(setting, settings)
    st.caption(REBUILD_BADGE)
    return value


def _draw_index_control(setting: settings_groups.Setting, settings) -> object:
    """Draw the control itself for draw_index_setting, labelled with the setting's plain name."""
    current = settings_groups.current_choice(setting, settings)
    label = setting.label
    key = index_widget_key(setting.key)
    check = setting.check
    if isinstance(check, settings_groups.WholeNumber):
        return st.number_input(
            label,
            min_value=check.low,
            max_value=check.high,
            value=min(max(current, check.low), check.high),
            step=check.step,
            help=setting.help,
            key=key,
        )
    if isinstance(check, settings_groups.OneOf):
        options = list(check.values)
        if current not in options:
            options.append(current)
        return st.selectbox(
            label,
            options,
            index=options.index(current),
            format_func=lambda value: check.name_for(value) or str(value),
            help=setting.help,
            key=key,
        )
    return st.checkbox(label, value=bool(current), help=setting.help, key=key)


def media_reading_available() -> bool:
    """Return whether the package PaperQA's PDF reader needs for images and tables is installed."""
    return importlib.util.find_spec("pypdfium2") is not None


def save_index_settings(chosen: dict, settings) -> None:
    """Save the index settings that differ from the ones in use, then draw the page again.

    Saving changes the index PaperQA looks for, so the next page load shows that the index needs building.
    """
    changed = {
        key: value
        for key, value in chosen.items()
        if value != settings_groups.current_choice(settings_groups.get_setting(key), settings)
    }
    if not changed:
        st.info(INDEX_SETTINGS_UNCHANGED_NOTE)
        return
    if changed.get("multimodal", settings_groups.MEDIA_OFF) != settings_groups.MEDIA_OFF and not media_reading_available():
        st.error(MEDIA_PACKAGE_NOTE)
        return
    for key, value in changed.items():
        saved_settings.save_value(key, value)
    st.session_state.index_settings_notice = INDEX_SETTINGS_SAVED_NOTICE
    st.rerun()


def render_index_settings_reset() -> None:
    """Offer to remove every saved index setting, once at least one is saved."""
    saved = saved_settings.load()
    if any(key in saved for key in INDEX_RESET_KEYS) and st.button(
        INDEX_SETTINGS_RESET_LABEL, key="index_settings_reset"
    ):
        saved_settings.forget(INDEX_RESET_KEYS)
        # The browser keeps the old values in controls it has already drawn, so draw new ones.
        st.session_state.index_settings_round = st.session_state.get("index_settings_round", 0) + 1
        st.rerun()


def render_changed_note(setting: settings_groups.Setting, changed: dict, index_changes: dict | None) -> None:
    """Say what a setting was when the last index was built, if it has changed since."""
    if setting.key in changed:
        index = describe_index_name(index_changes["index"], index_changes.get("name"))
        st.caption(f"Changed. The index {index} was built with `{changed[setting.key]}`.")


def render_reindex_settings(
    settings, index_changes: dict | None = None, busy: bool = False, no_rebuild: bool = False
) -> None:
    """Show each setting that cannot change without rebuilding the index, with a control where it can change.

    The controls sit in one form, so several can be changed and saved together; nothing is saved before then.
    index_changes comes from index_record.find_changes; each changed setting also says what it was.
    busy means a rebuild or an exhaustive search is under way or waiting to be confirmed, so no rebuild is
    offered. While a rebuild runs the settings cannot be saved either, because it is using them.
    no_rebuild means there is nothing a rebuild could index: the PDF folder cannot be found, or it has none of the
    PDFs in the paper list.
    """
    rebuilding = rebuild_client.get_run() is not None
    changed = {item["key"]: item["was"] for item in (index_changes or {}).get("settings", [])}
    with st.sidebar:
        st.subheader(REINDEX_SETTINGS_TITLE)
        st.caption(REINDEX_SETTINGS_NOTE)
        with st.expander("Library and index settings"):
            notice = st.session_state.pop("index_settings_notice", None)
            if notice:
                st.success(notice)
            chosen = {}
            with st.form("index_settings_form"):
                for setting in settings_groups.REINDEX_SETTINGS:
                    if setting.write is not None:
                        chosen[setting.key] = draw_index_setting(setting, settings)
                        render_changed_note(setting, changed, index_changes)
                        if setting.key == "multimodal":
                            st.caption(MEDIA_GUIDE)
                            st.caption(describe_index_model("enrichment_llm", settings))
                submitted = st.form_submit_button(INDEX_SETTINGS_SAVE_LABEL, disabled=rebuilding)
            if rebuilding:
                st.caption(REBUILD_LOCKED_NOTE)
            else:
                if submitted:
                    save_index_settings(chosen, settings)
                render_index_settings_reset()
                if (
                    not busy
                    and not no_rebuild
                    and st.button(REBUILD_LABEL, key="rebuild_offer_sidebar", help=REBUILD_HELP)
                ):
                    request_rebuild()
            # The settings with no control come last, below the ones that can be saved.
            for setting in settings_groups.REINDEX_SETTINGS:
                if setting.write is None:
                    st.markdown(f"{settings_groups.describe_setting(setting, settings)} {REBUILD_BADGE}")
                    st.caption(setting.help)
                    render_changed_note(setting, changed, index_changes)


def describe_index_model(key: str, settings) -> str:
    """Say which model is used for this part of indexing, and whether it is OpenAI's."""
    setting = settings_groups.get_setting(key)
    choice = settings_groups.current_choice(setting, settings)
    if isinstance(choice, dict):
        job = "Passages are found with" if key == "embedding" else "Pictures are described by"
        return f"{job} the local model {escape_markdown(local_llm.describe_model(choice))}."
    if key == "embedding":
        return f"Passages are found with OpenAI (`{choice}`), which is sent your PDFs' text."
    if openai_use.describes_pictures(settings):
        return f"No local picture model is set, so pictures are sent to OpenAI (`{choice}`) to be described."
    return f"No local picture model is set, so with enrichment pictures would go to OpenAI (`{choice}`)."


def redraw_after_model_change(notice_key: str, notice: str) -> None:
    """Show a notice on the next page, which is drawn at once. The rebuild estimate depends on the models too."""
    st.session_state[notice_key] = notice
    st.session_state.pop(REBUILD_ESTIMATE_STATE, None)
    st.rerun()


def redraw_after_index_model_change(notice_key: str, notice: str) -> None:
    """Do the same after a change of embedding or picture model.

    The index settings form lists the embedding model in use, and the browser keeps the old values in controls it has
    already drawn, so new ones are drawn.
    """
    st.session_state.index_settings_round = st.session_state.get("index_settings_round", 0) + 1
    redraw_after_model_change(notice_key, notice)


def draw_local_model_details(prefix: str, saved: dict | None, model_help: str, offer_thinking: bool) -> dict:
    """Draw the boxes for a model on a local server, starting at the saved details, and return what is in them."""
    providers = list(local_llm.PROVIDERS)
    provider = st.selectbox(
        "Local server type",
        providers,
        index=providers.index(saved["provider"]) if saved else 0,
        format_func=lambda key: local_llm.PROVIDERS[key]["label"],
        key=f"{prefix}_provider",
        help=LOCAL_LLM_PROVIDER_HELP,
    )
    # Each server type keeps its own address box, so picking another type shows that type's usual address.
    saved_address = saved["address"] if saved and saved["provider"] == provider else None
    address = st.text_input(
        "Server address",
        value=saved_address or local_llm.PROVIDERS[provider]["default_address"],
        key=f"{prefix}_address_{provider}",
        help=LOCAL_LLM_ADDRESS_HELP,
    )
    model = st.text_input("Model name", value=saved["model"] if saved else "", key=f"{prefix}_model", help=model_help)
    thinking_off = offer_thinking and st.checkbox(
        THINKING_OFF_LABEL,
        value=bool(saved and saved.get(local_llm.THINKING_OFF)),
        key=f"{prefix}_thinking_off",
        help=THINKING_OFF_HELP,
    )
    return local_llm.clean_config(provider, address, model, thinking_off)


def render_local_index_model(key: str, settings) -> None:
    """Show the sidebar panel for checking, saving and removing a local model used while indexing.

    Its details are saved with the other settings, so PaperQA's settings, the index warning and the presets follow
    them. Nothing can be changed while a rebuild runs, because it is using them.
    """
    panel = LOCAL_INDEX_MODELS[key]
    rebuilding = rebuild_client.get_run() is not None
    choice = settings_groups.current_choice(settings_groups.get_setting(key), settings)
    saved = choice if isinstance(choice, dict) else None
    prefix = f"local_llm_{key}"
    with st.sidebar, st.expander(panel.title):
        st.caption(describe_index_model(key, settings))
        notice = st.session_state.pop(f"{prefix}_notice", None)
        if notice:
            st.success(notice)
        st.markdown(panel.guide)
        # New boxes after each change, so they start at the details in use.
        boxes = index_widget_key(prefix)
        candidate = draw_local_model_details(boxes, saved, panel.model_help, panel.offer_thinking)
        name = setting_name(key)
        if st.button(f"Check {name}", key=f"{prefix}_check", help=panel.check_help):
            with st.spinner(LOCAL_CHECK_SPINNER):
                ready, message = panel.check(candidate, settings)
            (st.success if ready else st.error)(message)
        if st.button(f"Use this {name}", key=f"{prefix}_save", help=LOCAL_SAVE_HELP, disabled=rebuilding):
            with st.spinner(LOCAL_CHECK_SPINNER):
                ready, message = panel.check(candidate, settings)
            if ready:
                saved_settings.save_value(key, candidate)
                redraw_after_index_model_change(f"{prefix}_notice", f"{message} {panel.saved_notice}")
            else:
                st.error(f"{message} Nothing was changed.")
        if saved and st.button(
            f"Use OpenAI as the {name}", key=f"{prefix}_clear", help=panel.clear_help, disabled=rebuilding
        ):
            saved_settings.forget([key])
            redraw_after_index_model_change(f"{prefix}_notice", panel.cleared_notice)
        if rebuilding:
            st.caption(REBUILD_LOCKED_NOTE)


def setting_name(key: str) -> str:
    """Return a setting's label as it reads inside a sentence."""
    return settings_groups.get_setting(key).label.lower()


def scope_widget_key(setting_key: str) -> str:
    """Return a scope control's key, which changes after a scope change is saved or cancelled so it starts afresh."""
    return f"scope_setting_{setting_key}_{st.session_state.get('scope_settings_round', 0)}"


def draw_scope_setting(setting: settings_groups.Setting, settings, paper_list_found: bool) -> object:
    """Draw the control for a scope setting, starting at the value in use, and return the value left in it."""
    current = settings_groups.current_choice(setting, settings)
    key = scope_widget_key(setting.key)
    check = setting.check
    if isinstance(check, settings_groups.OneOf):
        options = list(check.values)
        return st.selectbox(
            setting.label,
            options,
            index=options.index(current),
            format_func=lambda value: check.name_for(value) or str(value),
            help=setting.help,
            key=key,
            disabled=not paper_list_found,
        )
    return st.checkbox(setting.label, value=bool(current), help=setting.help, key=key)


def plan_scope_change(changed: dict, active_index_dir: Path) -> dict:
    """Work out what saving these scope choices would do to the index in use.

    Returns "preview" (scope_change.preview_change), "indexed" (how many PDFs the index lists) and "error",
    which is set instead when the choices would leave nothing to search, or the PDF folder is missing or has no
    PDFs while the index does.
    """
    # Without the folder no PDF is in scope before or after, so the change would seem to remove nothing (#251).
    missing_folder = rebuild_client.describe_missing_folder(bootstrap.PAPER_DIR, SCOPE_FOLDER_MISSING_RESULT)
    if missing_folder:
        return {"preview": None, "indexed": 0, "error": missing_folder}
    now_scope, now_recurse = bootstrap.saved_scope()
    new_scope = changed.get("manifest_scope", now_scope)
    new_recurse = changed.get("recurse_subdirectories", now_recurse)
    listed = bootstrap.load_allowed_manifest_paths(bootstrap.MANIFEST_PATH)
    use_list = new_scope == settings_groups.MANIFEST_SCOPE_USE
    if scope_change.leaves_nothing_to_search(listed, use_list, new_recurse):
        return {"preview": None, "indexed": 0, "error": SCOPE_NOTHING_LEFT_NOTE}

    def in_scope(manifest_scope: str, recurse: bool) -> set[str]:
        allowed = scope_change.manifest_paths_in_scope(listed, manifest_scope, recurse)
        return scope_change.pdfs_in_scope(bootstrap.PAPER_DIR, allowed, recurse)

    indexed = bootstrap.get_index_entries(active_index_dir)
    # A folder with no PDFs at all hides what would be removed just as a missing one does (#255).
    if indexed and not scope_change.list_pdfs(bootstrap.PAPER_DIR, recurse=True):
        empty_folder = SCOPE_FOLDER_EMPTY_NOTE.format(folder=bootstrap.PAPER_DIR)
        return {"preview": None, "indexed": len(indexed), "error": empty_folder}
    preview = scope_change.preview_change(in_scope(now_scope, now_recurse), in_scope(new_scope, new_recurse), indexed)
    return {"preview": preview, "indexed": len(indexed), "error": None}


def describe_scope_change(preview: dict, active_index_dir: Path, friendly_name: str | None = None) -> str:
    """Return the warning shown before a scope change that adds or removes PDFs in the index in use is saved."""
    index = describe_index_name(active_index_dir.name, friendly_name)
    parts = [
        "**This changes the index you are using. It does not start a new one.** These settings are not part of "
        f"the index's name, so PaperQA keeps {index} and brings it into line with the new scope when you click "
        f"**{REBUILD_LABEL}**. Until then questions keep searching the index as it is. Nothing is saved until you "
        "confirm.",
        "\n".join(f"- {line}" for line in scope_change.describe_preview(preview)),
    ]
    return "\n\n".join(parts)


def save_scope_settings(changed: dict, notice: str) -> None:
    """Save the scope choices, then draw the page again with a notice and fresh controls."""
    for key, value in changed.items():
        saved_settings.save_value(key, value)
    st.session_state.scope_pending = None
    st.session_state.scope_settings_notice = notice
    st.session_state.scope_settings_round = st.session_state.get("scope_settings_round", 0) + 1
    st.rerun()


def request_scope_change(chosen: dict, settings, active_index_dir: Path) -> None:
    """Save the scope choices that differ from the ones in use, or hold them back for confirmation.

    A change that would add or remove PDFs in an index that already holds some waits for the user's
    confirmation, with the counts; any other change is saved at once.
    """
    changed = {
        key: value
        for key, value in chosen.items()
        if value != settings_groups.current_choice(settings_groups.get_setting(key), settings)
    }
    if not changed:
        st.info(INDEX_SETTINGS_UNCHANGED_NOTE)
        return
    plan = plan_scope_change(changed, active_index_dir)
    if plan["error"]:
        st.error(plan["error"])
        return
    if not plan["indexed"]:
        save_scope_settings(changed, SCOPE_EMPTY_INDEX_NOTICE)
    elif not scope_change.changes_index(plan["preview"]):
        save_scope_settings(changed, SCOPE_NO_CHANGE_NOTICE)
    else:
        st.session_state.scope_pending = {"values": changed, "preview": plan["preview"]}
        st.rerun()


def render_scope_pending(pending: dict, active_index_dir: Path) -> None:
    """Show what the scope change would do to the index, and save it only when the user confirms."""
    st.warning(describe_scope_change(pending["preview"], active_index_dir, index_names.get_name(active_index_dir)))
    if st.button(SCOPE_CONFIRM_LABEL, key="scope_confirm"):
        save_scope_settings(pending["values"], SCOPE_SAVED_NOTICE)
        return
    if st.button("Cancel", key="scope_cancel"):
        st.session_state.scope_pending = None
        st.session_state.scope_settings_round = st.session_state.get("scope_settings_round", 0) + 1
        st.rerun()


def render_scope_settings(settings) -> None:
    """Show the settings that decide which PDFs are searched, in one form, saved only after a confirmation.

    While a rebuild runs they cannot be saved, because it is using them.
    """
    rebuilding = rebuild_client.get_run() is not None
    paper_list_found = bootstrap.manifest_exists()
    with st.sidebar:
        with st.expander(SCOPE_SETTINGS_PANEL):
            notice = st.session_state.pop("scope_settings_notice", None)
            if notice:
                st.success(notice)
            st.caption(SCOPE_SETTINGS_NOTE)
            chosen = {}
            with st.form("scope_settings_form"):
                for setting in settings_groups.SCOPE_SETTINGS:
                    chosen[setting.key] = draw_scope_setting(setting, settings, paper_list_found)
                    if setting.key == "manifest_scope" and not paper_list_found:
                        st.caption(SCOPE_NO_PAPER_LIST_NOTE)
                submitted = st.form_submit_button(SCOPE_SETTINGS_SAVE_LABEL, disabled=rebuilding)
            if rebuilding:
                st.caption(REBUILD_LOCKED_NOTE)
                return
            pending = st.session_state.get("scope_pending")
            # Looked up only when needed, so drawing the panel alone never reads the index.
            if submitted:
                request_scope_change(chosen, settings, bootstrap.get_active_index_dir(settings))
            if pending:
                render_scope_pending(pending, bootstrap.get_active_index_dir(settings))


def render_usage(app_state: dict) -> None:
    with st.sidebar:
        st.header("Usage")
        st.metric("Queries this session", st.session_state.query_count)
        st.metric("Total cost this session", format_cost(st.session_state.total_cost))
        if st.button("Clear chat"):
            st.session_state.history = []
            st.session_state.total_cost = 0.0
            st.session_state.query_count = 0
            sync_persistent_state(app_state)
            st.rerun()


def describe_active_research_preset(presets: dict, active: list[str]) -> str:
    """Return Markdown saying which saved research presets match the settings in use."""
    if not presets:
        return NO_RESEARCH_PRESETS_NOTE
    if not active:
        return NO_ACTIVE_RESEARCH_PRESET_NOTE
    return "**Research preset:** " + ", ".join(escape_markdown(name) for name in active)


def research_preset_widget_key(name: str) -> str:
    """Return a preset control's key, which changes after each save, rename or delete so it starts afresh."""
    return f"research_preset_{name}_{st.session_state.get('research_preset_round', 0)}"


def redraw_research_presets(selected: str | None, notice: str | None = None) -> None:
    """Show a notice if given and draw the page again, with the preset list starting at the selected preset."""
    st.session_state.research_preset_selected = selected
    st.session_state.research_preset_round = st.session_state.get("research_preset_round", 0) + 1
    if notice:
        st.session_state.research_preset_notice = notice
    st.rerun()


def use_research_preset(name: str, preset: dict) -> None:
    """Put the preset's settings in place of the ones in use, then draw the page again with them.

    A preset that turns images and tables on is refused when the package for reading them is missing,
    as the index settings form refuses it.
    """
    media = preset.get(research_presets.INDEX, {}).get("multimodal", settings_groups.MEDIA_OFF)
    if media != settings_groups.MEDIA_OFF and not media_reading_available():
        st.error(MEDIA_PACKAGE_NOTE)
        return
    research_presets.pick_preset(preset)
    # The browser keeps the old values in controls it has already drawn, so draw new ones.
    st.session_state.answer_settings_round = st.session_state.get("answer_settings_round", 0) + 1
    st.session_state.index_settings_round = st.session_state.get("index_settings_round", 0) + 1
    redraw_research_presets(name, f"Now using the preset “{escape_markdown(name)}”.")


def rename_research_preset(old: str, new: str) -> None:
    """Give a preset a new name, or say why it cannot have it."""
    try:
        renamed = research_presets.rename_preset(old, new)
    except (ValueError, OSError) as exc:
        st.error(escape_markdown(str(exc)))
        return
    if renamed != old:
        redraw_research_presets(renamed, f"Renamed the preset to “{escape_markdown(renamed)}”.")


def render_research_preset_delete(name: str) -> None:
    """Offer to delete the preset, asking once more before it goes."""
    if st.session_state.get("research_preset_to_delete") != name:
        if st.button(RESEARCH_PRESET_DELETE_LABEL, key="research_preset_delete"):
            st.session_state.research_preset_to_delete = name
            st.rerun()
        return
    st.warning(f"Delete the preset “{escape_markdown(name)}”? This cannot be undone.")
    if st.button(RESEARCH_PRESET_DELETE_CONFIRM, key="research_preset_delete_confirm"):
        st.session_state.research_preset_to_delete = None
        research_presets.delete_preset(name)
        redraw_research_presets(None, f"Deleted the preset “{escape_markdown(name)}”.")
    if st.button(RESEARCH_PRESET_DELETE_CANCEL, key="research_preset_delete_cancel"):
        st.session_state.research_preset_to_delete = None
        st.rerun()


def render_saved_research_preset(presets: dict, active: list[str], saved: dict, rebuilding: bool) -> None:
    """Let the user pick a saved preset, see what it holds, and use, rename or delete it."""
    names = list(presets)
    selected = st.session_state.get("research_preset_selected")
    start = selected if selected in presets else (active[0] if active else names[0])
    name = st.selectbox(
        RESEARCH_PRESET_PICK_LABEL, names, index=names.index(start), key=research_preset_widget_key("pick")
    )
    preset = presets[name]
    for line in research_presets.describe_preset(preset):
        st.markdown(line)
    changes_index = research_presets.changes_index(preset, saved)
    if name in active:
        st.caption(RESEARCH_PRESET_IN_USE_NOTE)
    elif rebuilding and changes_index:
        st.caption(RESEARCH_PRESET_LOCKED_NOTE)
    else:
        if changes_index:
            st.caption(RESEARCH_PRESET_REBUILD_NOTE)
        if st.button(RESEARCH_PRESET_USE_LABEL, key="research_preset_use", help=RESEARCH_PRESET_USE_HELP):
            use_research_preset(name, preset)
    new_name = st.text_input(
        RESEARCH_PRESET_RENAME_LABEL,
        value=name,
        max_chars=research_presets.MAX_NAME_LENGTH,
        key=research_preset_widget_key(f"new_name_{name}"),
    )
    if st.button(RESEARCH_PRESET_RENAME_BUTTON, key="research_preset_rename"):
        rename_research_preset(name, new_name)
    render_research_preset_delete(name)


def save_research_preset(typed: str, include_index: bool, include_model: bool, saved: dict, model: dict | None) -> None:
    """Save the settings in use as a preset under the typed name, or say why it cannot be saved."""
    try:
        preset = research_presets.make_preset(saved, model, include_index, include_model)
        name, replaced = research_presets.save_preset(typed, preset)
    except (ValueError, OSError) as exc:
        st.error(f"{RESEARCH_PRESET_FAILED_NOTE} {escape_markdown(str(exc))}")
        return
    shown = escape_markdown(name)
    notice = f"The preset “{shown}” now holds the settings in use." if replaced else f"Saved the preset “{shown}”."
    redraw_research_presets(name, notice)


def render_research_preset_form(saved: dict, model: dict | None) -> None:
    """Let the user save the settings in use as a named preset, choosing which parts it includes."""
    with st.form("research_preset_form"):
        st.markdown(RESEARCH_PRESET_SAVE_TITLE)
        typed = st.text_input(
            RESEARCH_PRESET_NAME_LABEL,
            max_chars=research_presets.MAX_NAME_LENGTH,
            help=RESEARCH_PRESET_NAME_HELP,
            key=research_preset_widget_key("name"),
        )
        include_index = st.checkbox(
            RESEARCH_PRESET_INDEX_LABEL, value=True, help=RESEARCH_PRESET_INDEX_HELP, key="research_preset_index"
        )
        include_model = st.checkbox(
            RESEARCH_PRESET_MODEL_LABEL, value=True, help=RESEARCH_PRESET_MODEL_HELP, key="research_preset_model"
        )
        submitted = st.form_submit_button(RESEARCH_PRESET_SAVE_LABEL)
    if submitted:
        save_research_preset(typed, include_index, include_model, saved, model)


def render_research_preset_export(presets: dict) -> None:
    """Let the user download some or all saved presets as a presets file."""
    st.markdown(RESEARCH_PRESET_EXPORT_TITLE)
    names = st.multiselect(
        RESEARCH_PRESET_EXPORT_PICK_LABEL,
        list(presets),
        default=list(presets),
        key=research_preset_widget_key("export_pick"),
    )
    if not names:
        st.caption(RESEARCH_PRESET_EXPORT_NONE_NOTE)
        return
    include_model_details = False
    if research_presets.has_model_details(presets, names):
        include_model_details = st.checkbox(
            RESEARCH_PRESET_EXPORT_MODEL_LABEL,
            value=False,
            help=RESEARCH_PRESET_EXPORT_MODEL_HELP,
            key="research_preset_export_model",
        )
    st.download_button(
        RESEARCH_PRESET_EXPORT_LABEL,
        research_presets.export_text(presets, names, include_model_details),
        file_name=RESEARCH_PRESET_EXPORT_FILE_NAME,
        mime="application/json",
        # Downloading changes nothing here, so the page is not drawn again.
        on_click="ignore",
        key="research_preset_export",
    )


def describe_import(added: list[str], replaced: list[str], skipped: list[str]) -> str:
    """Return a notice saying which presets an import added, replaced and skipped."""

    def names(group: list[str]) -> str:
        return ", ".join(f"“{escape_markdown(name)}”" for name in group)

    parts = []
    if added:
        parts.append(f"Imported {names(added)}.")
    if replaced:
        parts.append(f"Replaced {names(replaced)}.")
    if skipped:
        parts.append(f"Skipped {names(skipped)}, because a saved preset has the same name.")
    return " ".join(parts)


def import_research_presets(imported: dict, replace: bool) -> None:
    """Save the checked presets from a file, then draw the page again with the first one picked."""
    try:
        added, replaced, skipped = research_presets.import_presets(imported, replace)
    except OSError as exc:
        st.error(f"{RESEARCH_PRESET_IMPORT_FAILED_NOTE} {escape_markdown(str(exc))}")
        return
    st.session_state.research_preset_file_notice = describe_import(added, replaced, skipped)
    picked = (added + replaced)[:1]
    redraw_research_presets(picked[0] if picked else st.session_state.get("research_preset_selected"))


def render_research_preset_import(presets: dict) -> None:
    """Let the user pick a presets file, see what it holds, and import it once it has been checked."""
    st.markdown(RESEARCH_PRESET_IMPORT_TITLE)
    uploaded = st.file_uploader(
        RESEARCH_PRESET_IMPORT_FILE_LABEL,
        type=["json"],
        help=RESEARCH_PRESET_IMPORT_FILE_HELP,
        max_upload_size=1,
        # A new key after each import clears the file picked.
        key=research_preset_widget_key("import_file"),
    )
    if uploaded is None:
        return
    imported, problems = research_presets.check_import(uploaded.getvalue())
    if problems:
        st.error("\n".join([RESEARCH_PRESET_IMPORT_REFUSED_NOTE, ""] + [f"- {escape_markdown(p)}" for p in problems]))
        return
    shown = ", ".join(escape_markdown(name) for name in imported)
    count = len(imported)
    st.markdown(f"The file holds {count} preset{'' if count == 1 else 's'}: {shown}")
    with_model = sum(1 for name in imported if research_presets.has_model_details(imported, [name]))
    if with_model:
        st.caption(RESEARCH_PRESET_IMPORT_MODEL_NOTE.format(count=with_model))
    replace = False
    clashes = research_presets.find_clashes(presets, imported)
    if clashes:
        replace = st.checkbox(
            RESEARCH_PRESET_IMPORT_REPLACE_LABEL,
            value=False,
            help="Saved presets with these names: " + ", ".join(escape_markdown(name) for name in clashes)
            + ". Leave this off to keep them and skip those in the file.",
            key="research_preset_import_replace",
        )
    if st.button(RESEARCH_PRESET_IMPORT_LABEL, key="research_preset_import"):
        import_research_presets(imported, replace)


def render_research_preset_files(presets: dict) -> None:
    """Let the user export saved presets to a file and import presets from one."""
    with st.expander(RESEARCH_PRESET_FILES_PANEL):
        notice = st.session_state.pop("research_preset_file_notice", None)
        if notice:
            st.success(notice)
        st.caption(RESEARCH_PRESET_FILES_NOTE)
        if presets:
            render_research_preset_export(presets)
        render_research_preset_import(presets)


def render_research_presets(slot) -> None:
    """Show which saved research preset is in use; let the user save, use, rename, delete, import and export presets.

    The presets are read against the saved choices, so a setting changed in the sidebar after using a
    preset shows that the preset is no longer in use. Some controls save without drawing the page again,
    so this is drawn after them, into a slot kept for it at the top of the sidebar.
    """
    presets = research_presets.load()
    saved = saved_settings.load()
    model = local_llm.load_config()
    active = research_presets.find_active(presets, saved, model)
    with slot:
        st.subheader(RESEARCH_PRESETS_TITLE)
        st.markdown(describe_active_research_preset(presets, active))
        with st.expander(RESEARCH_PRESETS_PANEL):
            notice = st.session_state.pop("research_preset_notice", None)
            if notice:
                st.success(notice)
            st.caption(RESEARCH_PRESETS_NOTE)
            if presets:
                render_saved_research_preset(presets, active, saved, rebuild_client.get_run() is not None)
            render_research_preset_form(saved, model)
        render_research_preset_files(presets)


def use_chosen_library(library: libraries.Library) -> None:
    """Point the page at a library that was just switched to, and draw it again for that library.

    The spare query process read the old library when it started, so it is replaced; results found in the old
    library's kept answers, and its rebuild estimate, are dropped.
    """
    bootstrap.use_library(library)
    query_client.discard()
    for key in ("answer_search_found", "answer_search_to_delete", REBUILD_ESTIMATE_STATE):
        st.session_state.pop(key, None)
    st.rerun()


def add_library(name: str, paper_dir: str, paper_list: str, busy: bool) -> None:
    """Add a library and switch to it, or say why not."""
    if busy:
        st.warning(LIBRARY_BUSY_NOTE)
        return
    try:
        library = libraries.add(name, paper_dir, paper_list, bootstrap.FIRST_LIBRARY, bootstrap.ENV_INDEX_DIR)
    except ValueError as exc:
        st.error(str(exc))
        return
    use_chosen_library(library)


def render_library_remove(name: str, busy: bool) -> None:
    """Remove the library in use from the list after a confirm step; no PDF or index file is deleted."""
    if not st.session_state.get("library_remove_pending"):
        if st.button(LIBRARY_REMOVE_LABEL, key="library_remove", disabled=busy):
            st.session_state.library_remove_pending = True
            st.rerun()
        return
    st.warning(LIBRARY_REMOVE_CONFIRM.format(name=escape_markdown(name)))
    if st.button("Remove", key="library_remove_confirm", disabled=busy):
        st.session_state.library_remove_pending = False
        use_chosen_library(libraries.remove(name, bootstrap.FIRST_LIBRARY))
        return
    if st.button("Cancel", key="library_remove_cancel"):
        st.session_state.library_remove_pending = False
        st.rerun()


def render_library_picker(busy: bool) -> None:
    """Show the Library picker, with Add library and Remove library; switching is off while busy."""
    found, current = libraries.load(bootstrap.FIRST_LIBRARY)
    names = [library.name for library in found]
    with st.sidebar:
        # Keyed by the library in use, so a switch made in another tab shows here too.
        chosen = st.selectbox(
            LIBRARY_LABEL, names, index=names.index(current), key=f"library_picker_{current}",
            help=LIBRARY_HELP, disabled=busy,
        )
        # Both containers are always drawn, so what comes and goes in them never moves the panels below; see
        # render_settings_reset.
        with st.container():
            if busy:
                st.caption(LIBRARY_BUSY_NOTE)
            if chosen != current:
                if busy:
                    st.warning(LIBRARY_BUSY_NOTE)
                else:
                    use_chosen_library(libraries.switch(chosen, bootstrap.FIRST_LIBRARY))
                    return
            if len(names) > 1:
                render_library_remove(current, busy)
        with st.expander(LIBRARY_ADD_TITLE):
            with st.form("library_add_form", clear_on_submit=True):
                name = st.text_input("Library name", max_chars=libraries.MAX_LENGTH)
                paper_dir = st.text_input(
                    "PDF folder", help="The top folder. PDFs in all its subfolders, at any depth, are included."
                )
                paper_list = st.text_input("Paper list (optional)", help="A manifest.csv for this library.")
                submitted = st.form_submit_button(LIBRARY_ADD_LABEL, disabled=busy)
        with st.container():
            if submitted:
                add_library(name, paper_dir, paper_list, busy)


def render_sidebar(
    app_state: dict, settings, index_changes: dict | None = None, busy: bool = False, no_rebuild: bool = False
) -> tuple[str, dict]:
    """Show the sidebar: the library, research presets, then settings in two groups; return the search mode and
    one-off changes."""
    render_library_picker(busy)
    with st.sidebar:
        st.header("Settings")
        presets_slot = st.container()
    search_mode, one_off = render_instant_settings(settings)
    render_reindex_settings(settings, index_changes, busy, no_rebuild)
    for key in LOCAL_INDEX_MODELS:
        render_local_index_model(key, settings)
    render_scope_settings(settings)
    render_usage(app_state)
    # Last, so it reads the choices every control above has saved during this run.
    render_research_presets(presets_slot)
    return search_mode, one_off


def render_local_llm_setup() -> None:
    """Show the sidebar panel for checking, saving and removing local LLM settings."""
    saved = local_llm.load_config()
    with st.sidebar, st.expander("Local LLM setup"):
        st.caption(local_llm.describe_answer_model(saved, bootstrap.MODEL_NAME))
        notice = st.session_state.pop("local_llm_notice", None)
        if notice:
            st.success(notice)
        st.markdown(LOCAL_LLM_GUIDE)
        candidate = draw_local_model_details("local_llm", saved, LOCAL_LLM_MODEL_HELP, offer_thinking=True)

        if st.button("Check connection", key="local_llm_check", help=LOCAL_LLM_CHECK_HELP):
            ready, message = local_llm.check_connection(candidate)
            (st.success if ready else st.error)(message)
        if st.button("Use this local model", key="local_llm_save", help=LOCAL_LLM_SAVE_HELP):
            ready, message = local_llm.check_connection(candidate)
            if ready:
                local_llm.save_config(candidate)
                redraw_after_model_change("local_llm_notice", f"{message} Answers will now use this local model.")
            else:
                st.error(f"{message} Nothing was changed.")
        if saved and st.button("Switch back to OpenAI", key="local_llm_clear", help=LOCAL_LLM_CLEAR_HELP):
            local_llm.clear_config()
            redraw_after_model_change("local_llm_notice", "Answers will now use OpenAI again.")


def render_history(history: list[dict]) -> None:
    for item in history:
        with st.chat_message(item["role"]):
            st.markdown(escape_dollars(item["content"]))
            if item["role"] == "assistant" and "cost" in item:
                render_copy_button(item["content"], key=f"copy_history_{item.get('id', 0)}")
                render_source_passages(item.get("contexts", []), key=f"history_{item.get('id', 0)}")
                render_answer_settings(item.get("settings"))
                if "report_path" in item:
                    render_exhaustive_report(item["report_path"])
                st.caption(f"Cost: {format_cost(item['cost'])}")
                if item.get("save_error"):
                    st.caption(f"{ANSWER_NOT_SAVED_NOTE} {escape_markdown(item['save_error'])}")


def render_estimate(search_mode: str, one_off: dict) -> None:
    """Show a rough sense of what the next question will cost and how long it will take.

    The settings are built again here, after the sidebar may have saved a change, with any one-off values
    on top, just as the query process will build them, so the estimate follows every control at once.
    """
    local = bool(local_llm.load_config())
    if search_mode == EXHAUSTIVE_MODE:
        st.markdown(f"{ESTIMATE_LABEL} {estimate.badge(estimate.LOCAL if local else estimate.HIGHER_COST)}")
        st.caption(EXHAUSTIVE_LOCAL_ESTIMATE_NOTE if local else EXHAUSTIVE_ESTIMATE_NOTE)
        return
    settings = bootstrap.build_settings()
    settings_groups.apply_usable(settings, one_off)
    result = estimate.estimate_question(settings, local=local)
    st.markdown(f"{ESTIMATE_LABEL} {estimate.badge(estimate.label_for(result))} {estimate.summarize(result)}")
    with st.expander(ESTIMATE_DETAILS_TITLE):
        for line in estimate.describe_estimate(result):
            st.caption(line)


def render_openai_use(search_mode: str) -> None:
    """Say whether the next question or rebuild sends anything to OpenAI, from the settings saved by now."""
    st.caption(openai_use.describe(bootstrap.build_settings(), exhaustive=search_mode == EXHAUSTIVE_MODE))


def describe_query_failure(exc: BaseException) -> str:
    """Return the error, and the errors grouped under it, if any, that say something else."""
    top = f"{type(exc).__name__}: {exc}"
    children = getattr(exc, "exceptions", None) or ()
    underlying = [line for child in children for line in flatten_exception_messages(child) if line.strip() != top]
    listed = f"Underlying error(s):\n```\n{chr(10).join(underlying)}\n```\n\n" if underlying else ""
    return (
        "Indexing/search failed.\n\n"
        "Top-level error:\n"
        f"```\n{top}\n```\n\n"
        f"{listed}"
        "This usually means one document or a parsing/indexing step failed."
    )


def answer_question(
    question: str, one_off: dict | None = None, can_rebuild: bool = True
) -> tuple[str, float | None, list[dict], dict | None, str | None]:
    """Run one query and show its answer, or its failure; return what to record in the history.

    The cost is None when there was nothing to search, so the question was not run. can_rebuild says whether the page
    offers a rebuild.
    """
    with st.spinner("Searching PDFs..."):
        try:
            answer, cost, contexts, recorded_settings, save_error = run_query_subprocess(question, one_off)
        except (NoIndexError, EveryPdfFailedError) as exc:
            if isinstance(exc, EveryPdfFailedError):
                answer = f"{exc} {EVERY_PDF_FAILED_NOTE}"
            else:
                answer = NO_INDEX_NOTE if can_rebuild else NO_INDEX_NO_REBUILD_NOTE
            st.markdown(answer)
            return answer, None, [], None, None
        except Exception as exc:
            answer = describe_query_failure(exc)
            # Only a failure reported by the question's own process knows what was spent before it.
            cost = getattr(exc, "cost", 0.0)
            st.error(answer)
            st.caption(f"Cost: {format_cost(cost)}")
            st.code("".join(traceback.format_exception(exc)))
            return answer, cost, [], None, None
        st.markdown(escape_dollars(answer))
        render_copy_button(answer, key=f"copy_current_{len(st.session_state.history)}")
        render_source_passages(contexts, key=f"current_{len(st.session_state.history)}")
        render_answer_settings(recorded_settings)
        st.caption(f"Cost: {format_cost(cost)}")
        return answer, cost, contexts, recorded_settings, save_error


def submit_question(
    question: str, app_state: dict, one_off: dict | None = None, can_rebuild: bool = True
) -> None:
    """Record a Query-mode question, answer it, and add the answer and its cost to the session.

    one_off holds settings changed for this question only. They are used once: afterwards the one-off
    controls start again, switched off. can_rebuild says whether the page offers a rebuild. A question that was
    not run, because there is nothing to search, keeps its reply in the chat but is not counted.
    """
    st.session_state.history.append({"role": "user", "content": question})
    sync_persistent_state(app_state)
    with st.chat_message("user"):
        st.markdown(escape_dollars(question))

    with st.chat_message("assistant"):
        answer, cost, contexts, recorded_settings, save_error = answer_question(question, one_off, can_rebuild)
    st.session_state.one_off_round = st.session_state.get("one_off_round", 0) + 1

    item = {"role": "assistant", "id": len(st.session_state.history), "content": answer}
    if cost is not None:
        # render_history draws Copy answer, the sources and the cost only for a reply that has a cost.
        item |= {"cost": cost, "contexts": contexts, "settings": recorded_settings}
        st.session_state.total_cost += cost
        st.session_state.query_count += 1
    if save_error:
        item["save_error"] = save_error
    st.session_state.history.append(item)
    sync_persistent_state(app_state)
    st.rerun()


def main() -> None:
    """Draw the page. Streamlit reruns this file from the top on every interaction."""
    st.title("PDF Research Assistant")

    # Another browser tab may have switched library since this page was drawn.
    bootstrap.reload_library()
    settings = bootstrap.build_settings()
    active_index_dir = bootstrap.get_active_index_dir(settings)
    indexed_count = bootstrap.get_indexed_doc_count(index_dir=active_index_dir)
    # An index holding PDFs was built with the settings in use, so it becomes the one to compare against.
    # An empty one may mean a library or index setting changed since the last index was built.
    if indexed_count:
        index_record.remember(settings, active_index_dir)
        index_changes = None
    else:
        index_changes = index_record.find_changes(settings, active_index_dir)
    # Friendly names sit beside the index folders, keyed by folder name.
    names = index_names.load(active_index_dir.parent)
    if index_changes:
        index_changes = index_changes | {"name": names.get(index_changes["index"])}
    failed_files = bootstrap.get_failed_files(index_dir=active_index_dir)
    missing_folder = rebuild_client.describe_missing_folder(bootstrap.PAPER_DIR)
    # Read once for the whole page, as the folder can be on a slow synced drive.
    files_in_scope = set() if missing_folder else bootstrap.get_files_in_scope(bootstrap.PAPER_DIR)
    # Without the folder there is nothing to compare the paper list or the index with.
    missing_listed = [] if missing_folder else bootstrap.get_missing_listed_files(files_in_scope)
    # Only the rows whose PDF is in the folder count, as the others can never be indexed (#187).
    manifest_count = len(bootstrap.get_allowed_paths()) - len(missing_listed)
    nothing_in_scope = bool(missing_listed) and not manifest_count
    if not missing_folder and not files_in_scope and not missing_listed:
        # No paper list is in use and the folder has no PDFs, so it is as good as missing.
        missing_folder = rebuild_client.describe_no_pdfs(bootstrap.PAPER_DIR, 0, bootstrap.saved_scope()[1])
    # A rebuild would index nothing, and would remove every PDF the index holds.
    no_rebuild = bool(missing_folder) or nothing_in_scope
    unindexed_count = out_of_scope_count = 0
    if not no_rebuild:
        unindexed_count = len(bootstrap.get_unindexed_files(active_index_dir, files_in_scope=files_in_scope))
        out_of_scope_count = len(bootstrap.get_out_of_scope_files(active_index_dir, files_in_scope=files_in_scope))
    if no_rebuild and st.session_state.get("rebuild_pending"):
        # The PDFs went missing at the confirm step, so there is nothing left to confirm.
        end_rebuild_pending()
    exhaustive_pending = st.session_state.get("exhaustive_pending")
    exhaustive_run = st.session_state.get("exhaustive_run")
    # A rebuild and a question both write to the index, so only one of them goes ahead at a time.
    rebuilding = rebuild_client.get_run() is not None
    rebuild_busy = rebuilding or bool(st.session_state.get("rebuild_pending"))
    busy = bool(exhaustive_pending or exhaustive_run or rebuild_busy)
    render_index_banner(
        # The warning about changed settings says to rebuild, which cannot be done without PDFs.
        None if no_rebuild else index_changes,
        select_index_status(
            indexed_count, manifest_count, unindexed_count, out_of_scope_count, missing_folder, nothing_in_scope
        ),
        rebuilding,
    )
    if not rebuilding:
        render_missing_listed(missing_listed, manifest_count)
    render_rebuild(
        settings,
        active_index_dir,
        manifest_count,
        indexed_count,
        out_of_date=not no_rebuild
        and index_needs_rebuild(indexed_count, manifest_count, failed_files, unindexed_count, out_of_scope_count),
        busy=busy,
    )
    render_active_index(
        describe_active_index(
            active_index_dir,
            bootstrap.MANIFEST_PATH,
            manifest_count,
            bootstrap.PAPER_DIR,
            names.get(active_index_dir.name),
            len(missing_listed),
        )
    )
    render_failed_files(failed_files)

    # Loads PaperQA in a spare query process while the question is being typed.
    query_client.prepare()
    app_state = get_persistent_app_state()
    init_session_state(app_state)
    search_mode, one_off = render_sidebar(app_state, settings, index_changes, busy, no_rebuild)
    render_answer_search()
    render_history(st.session_state.history)

    if not busy:
        render_estimate(search_mode, one_off)
    render_openai_use(search_mode)
    # Style-only HTML takes no room on the page.
    st.html(QUESTION_BOX_STYLE)
    question = st.chat_input("Ask a question about your PDFs...", disabled=busy)

    if exhaustive_run:
        render_exhaustive_run(exhaustive_run, app_state)
    elif exhaustive_pending:
        render_exhaustive_pending(exhaustive_pending, app_state)
    elif question and rebuild_busy:
        # The chat box is switched off, so this is a question sent just as a rebuild began. It must not run.
        st.warning(REBUILD_QUESTION_NOTE)
    elif question and search_mode == EXHAUSTIVE_MODE:
        plan_exhaustive_question(question)
    elif question:
        submit_question(question, app_state, one_off, can_rebuild=not no_rebuild)


main()
