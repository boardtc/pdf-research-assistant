# Settings and features reference

Every setting and part of the page, explained once. The [README](../README.md) says which of these to change for each task. Files, environment variables and the code layout are in [Files and internals](internals.md).

Each setting starts with a short list: the PaperQA setting it changes, its values and default, and what it does to the cost and time of a question.

- [How settings are saved](#how-settings-are-saved)
- Answer settings: [Search mode](#search-mode), [Quality preset](#quality-preset), [Passages gathered](#passages-gathered), [Most sources in the answer](#most-sources-in-the-answer), [Answer length](#answer-length), [Answer template](#answer-template), [Grounding](#grounding), [Before-answer prompt](#before-answer-prompt), [Speed limits](#speed-limits), [One-off settings](#one-off-settings)
- Library and index settings: [Saving them and the changed-settings warning](#library-and-index-settings), [Embedding model](#embedding-model), [Chunk size](#chunk-size), [Chunk overlap](#chunk-overlap), [Images and tables](#images-and-tables), [Whole-page pictures](#whole-page-pictures), [Settings you cannot change](#settings-you-cannot-change)
- [Libraries](#libraries)
- Which PDFs are searched: [Paper list](#paper-list), [Search subfolders](#search-subfolders), [Saving the scope](#saving-the-scope)
- Local models: [Local LLM setup](#local-llm-setup), [Local embedding model](#local-embedding-model), [Local picture model](#local-picture-model), [Speed of local models](#speed-of-local-models), [What is sent to OpenAI](#what-is-sent-to-openai)
- [Research presets](#research-presets), [Import and export](#import-and-export)
- Features: [Index name](#index-name), [Rebuild the index](#rebuild-the-index), [The next-question estimate](#the-next-question-estimate), [Answers](#answers), [Search previous answers](#search-previous-answers), [Exhaustive search](#exhaustive-search), [Command line](#command-line)

## How settings are saved

The sidebar has two groups of settings. The two groups are defined in `src/pdf_research_assistant/settings_groups.py`.

- **Applies to your next question**: the search mode, the quality preset, the passages gathered and most sources in the answer, the answer length, the answer template, the grounding mode, the before-answer prompt, the speed limits, the one-off settings panel and the local LLM setup. Change these whenever you like; the index is not rebuilt.
- **Needs an index rebuild**: the library and index settings: the PDF folder, embedding model, PDF reader, chunk size and overlap, whole-page pictures, and images and tables. Each is marked `Needs rebuild`, because changing any of them means every PDF has to be indexed again (except a PDF folder that has only [moved](#when-the-pdf-folder-moves)). This group matches the settings PaperQA uses to name an index.

A changed answer setting is saved straight away in `saved_settings.json` in the project folder, which Git ignores, and applies to the next question in the app and the CLI. **Go back to the default settings** removes every saved choice. The library and index settings and the scope are saved there too, but only when you click their save button.

Exhaustive search ignores the quality preset and the passage, source, length, template, grounding and before-answer prompt settings, because it checks every passage in scope and writes no combined answer, but it follows the speed limits.

## Answer settings

### Search mode

- Values: `Query` (default) or `Exhaustive`.
- Not a PaperQA setting: it picks which of the app's two ways of searching runs.
- Cost and time: Exhaustive checks every passage in scope, so it costs and takes far more. It shows its own estimate and asks before it spends anything.

`Query` is a normal PaperQA question. `Exhaustive` checks every chunk of every paper in scope: see [Exhaustive search](#exhaustive-search).

### Quality preset

- PaperQA settings: `answer.evidence_k`, `answer.answer_max_sources`, `answer.answer_length`, `answer.evidence_summary_length` and `agent.agent_type`.
- Values: Fast, Balanced (default), High quality, Debug. Shows as Custom once you change one of its numbers.
- Cost and time: High quality costs and takes about twice as long as Balanced. Fast usually takes about half as long.

**Quality preset** is a quick way to set how thoroughly PaperQA searches and answers. Each preset follows one of PaperQA's own bundled presets (in `paperqa/configs`) or its defaults, and sets five PaperQA settings: `answer.evidence_k`, `answer.answer_max_sources`, `answer.answer_length`, `answer.evidence_summary_length` (how long each passage's summary is) and `agent.agent_type` (whether the model plans each search or PaperQA runs fixed steps):

| Preset | Passages | Sources | Answer | Passage summary | Search steps | Follows |
|---|---|---|---|---|---|---|
| **Fast** | 5 | 3 | 50 to 100 words | 25 to 50 words | Fixed steps | `fast.json` |
| **Balanced** (PaperQA default) | 10 | 5 | about 200 words | about 100 words | Planned by the model | PaperQA's defaults |
| **High quality** | 20 | 5 | about 200 words | about 100 words | Planned by the model | `high_quality.json` |
| **Debug** | 2 | 2 | 50 to 100 words | 25 to 50 words | Planned by the model | `debug.json` |

With fixed steps PaperQA asks the answer model for a few searches, then searches, gathers evidence and answers in that order and makes one call to finish, instead of having the model choose each step; that saves several model calls, and the passages are read once rather than each time the model gathers more evidence, so a question usually takes about half as long. High quality reads twice as many passages as Balanced, so it costs and takes roughly twice as long. Debug is the smallest real run, for checking that the app and your PDFs work. The `Next question:` estimate follows the preset you pick.

The bundled presets also change settings that live elsewhere: how many requests are sent at once belongs to **Speed limits**, the chunk size and document details in `high_quality.json` would need an index rebuild, and `debug.json`'s Anthropic model would replace the answer model. Those are left out, and so are the answer template, grounding and before-answer prompt, so a preset combines with any of them.

Picking a preset replaces any passages, sources or answer length you set before. You can still change those afterwards: your change is used on top of the preset, and the preset then shows as **Custom**. Changing a number back to the preset's own value shows the preset's name again.

### Passages gathered

- PaperQA setting: `answer.evidence_k`.
- Values: 1 to 30. Default 10 (PaperQA's default).
- Cost and time: the model reads each passage, so more passages cost more and take longer.

**Passages gathered** is how many passages are pulled from your PDFs and checked against the question. The model reads each one, so more passages cost more and take longer, but can find evidence that fewer would miss.

### Most sources in the answer

- PaperQA setting: `answer.answer_max_sources`.
- Values: 1 to 15. Never more than the passages gathered are used. Default 5 (PaperQA's default).
- Cost and time: more sources cost a little more.

**Most sources in the answer** is the largest number of the gathered passages the answer may cite. More sources cost a little more, because the model is sent more text to write the answer from.

An answer cannot cite more passages than were gathered. If you set **Passages gathered** below this number, the box shows the lower number, the line under it says so, and that is what the next question uses. Your own choice is kept, and comes back when you gather enough passages again. For example, with 5 sources chosen, gathering 4 passages limits the answer to 4 sources, and gathering 10 again puts it back to 5. A number you pick while it is limited becomes your new choice. The same happens in the app, in the one-off settings and on the command line, and the settings listed under each answer show the number that was really used.

### Answer length

- PaperQA setting: `answer.answer_length`.
- Values: Short, Standard (default), Long.
- Cost and time: a longer answer costs a little more and takes a little longer.

**Answer length** sets the phrase that tells the model how long to write:

- **Short**: "50 to 100 words", the phrase PaperQA's own fast preset uses.
- **Standard** (PaperQA default): "about 200 words, but can be longer".
- **Long**: "about 400 words, but can be longer".

A longer answer costs a little more and takes a little longer, because the model writes more, but the same passages are read either way.

### Answer template

- PaperQA setting: `prompts.qa`.
- Values: Direct answer (default), Study notes, Compare sources, Contradictions only.
- Cost and time: hardly change.

**Answer template** shapes the answer for your research task. Each template sets PaperQA's answer prompt, `prompts.qa`, which PaperQA uses to write the answer from the passages it found. A template is PaperQA's own prompt with its style sentence ("Write in the style of a scientific article...") swapped for an instruction of its own, so the passages, the question, the answer length and the citation rules stay as PaperQA wrote them:

- **Direct answer** (PaperQA default): PaperQA's own prompt, unchanged. A short, article-style reply to the question.
- **Study notes**: a one-sentence summary, then short bullet points under brief headings, covering the key terms, findings and methods.
- **Compare sources**: what each source finds or argues about the question in turn, then where they agree and where they differ.
- **Contradictions only**: only the points where the sources disagree, with what each side claims. If they do not disagree, the answer says so.

The same passages are found and read whichever template you pick, so the cost and time hardly change. The answer is not rewritten after PaperQA writes it, except that a quote not found in the passages loses its quote marks (see [Answers](#answers)).

### Grounding

- PaperQA settings: `prompts.system` and `answer.evidence_relevance_score_cutoff`.
- Values: Strictly grounded, Balanced (default), Exploratory.
- Cost and time: hardly change.

**Grounding** sets how closely the answer must keep to the passages PaperQA found. Each mode sets two PaperQA settings: the system prompt, `prompts.system`, which PaperQA sends with the request that writes the answer, and `answer.evidence_relevance_score_cutoff`, the lowest relevance score (out of 10) a passage needs to be sent to that request at all. A mode adds one instruction after PaperQA's own system prompt ("Answer in a direct and concise tone..."):

- **Strictly grounded**: the answer may use only what the passages say, with no facts or explanations from the model's own knowledge and every claim cited. If the passages do not directly answer the question, it replies "I cannot answer." Passages scored below 5 out of 10 are left out. Expect "I cannot answer" more often.
- **Balanced** (PaperQA default): PaperQA's own system prompt and its cutoff of 1. The answer is written from the passages and cites them.
- **Exploratory**: the answer may add widely accepted background knowledge to explain terms or connect the findings. Each sentence the passages do not support ends with `(Extra background information)` and has no citation. When the passages cover only part of the question, it answers that part and says what the sources do not cover. Same cutoff as Balanced.

Grounding leaves the answer prompt, `prompts.qa`, to the answer template, so any mode works with any template. The same passages are found and read in every mode, so the cost and time hardly change; Strictly grounded may send fewer of them to the answer.

### Before-answer prompt

- PaperQA setting: `prompts.pre`.
- Values: any text up to 2,000 characters, with `{question}` as the only value it can fill in. Default empty, which turns it off.
- Cost and time: one more call to the answer model, so a little more money and a few seconds more per question.

**Before-answer prompt** is optional text. When it is set, PaperQA sends it to the answer model, with `{question}` replaced by your question, before the answer is written, and adds the reply after the passages as "Extra background information" for the answer to use. For example:

```text
List the technical terms and abbreviations in this question and say in a few words what each means: {question}
```

It differs from the answer template: a template changes the request that writes the answer, while the before-answer prompt is a request of its own that runs first, on the question alone. So it costs one more call to the answer model, a little more money and a few seconds more per question, and the `Next question:` estimate counts it. It is sent with the same system prompt as the answer, so the grounding mode applies to it too. `{question}` is the only value it can fill in; write `{{` and `}}` for braces of your own. It can be up to 2,000 characters. Leave the box empty to turn it off. Because the reply is added to the passages, PaperQA writes an answer even when no passage was relevant, rather than saying it found nothing; with Strictly grounded the model is still told to reply "I cannot answer." when the passages do not answer the question.

PaperQA also has an after-answer prompt, `prompts.post`, which the app does not offer. In the PaperQA version the app uses (2026.8.12) it is filled in with the question only, never the answer, and its reply replaces the answer and is then added a second time, so the answer that was written is lost.

### Speed limits

- PaperQA settings: `rate_limit` (tokens a minute) and `request_limit` (requests a minute) in each model config, and `answer.max_concurrent_requests` (requests sent at once).
- Values: Low limits, Standard, High limits (default).
- Cost and time: no change to the cost. A profile that fits your account makes long runs as fast as they can be.

**Speed limits** sets how fast PaperQA may send requests to the model. Pick the profile that fits your OpenAI account's limits, which you can see at [platform.openai.com/settings/organization/limits](https://platform.openai.com/settings/organization/limits):

| Profile | Tokens a minute | Requests a minute | At once (question) | At once (exhaustive) |
|---|---|---|---|---|
| Low limits | 30,000 | 500 | 4 | 4 |
| Standard | 200,000 | 500 | 5 | 10 |
| High limits (default) | 1,500,000 | 4,000 | 10 | 40 |

- **Low limits** suits a new or low-tier account. Ordinary questions are fine, but exhaustive search can take hours.
- **Standard** uses PaperQA's own figures for `gpt-4o-mini` on OpenAI's first paid tier.
- **High limits** suits an account allowed about 2,000,000 tokens and 5,000 requests a minute, with some room to spare.

A profile above your account's limits makes OpenAI turn requests away, and PaperQA waits and retries, which is slower. A profile below them makes long runs slower than they need to be. The profile does not change the cost of a question. With a local model there are no account limits, so only the number of requests sent at once matters.

PaperQA's rate limiter counts each request's length, and pictures are counted by their size as text, so with images and tables on a single passage can use a large share of a minute's tokens. On its own the rate limiter fails a request that has waited 60 seconds for its turn. The app lets a question's requests wait for as long as the question may run (`agent.timeout`, 500 seconds by default), and exhaustive search's requests wait for as long as it takes, so passages wait their turn instead of failing.

### One-off settings

- Not a separate PaperQA setting: it sends other values of the settings above with one question.
- Cost and time: those of the values you pick.

To try other values on one question without changing your usual settings, open **Change for the next question only** and switch on **Use different settings for my next question**. The passage, source, length, template and grounding controls appear, starting at your usual values. Whatever you change there is sent with your next Query-mode question only: nothing is saved, and the switch turns itself off once the answer arrives. Exhaustive search ignores these values too.

## Library and index settings

Open **Library and index settings** in the **Needs an index rebuild** group to change how your PDFs are indexed:

| Setting | What it changes in PaperQA | Affects |
| --- | --- | --- |
| [Embedding model](#embedding-model) | `embedding`: `text-embedding-3-small` (default), `text-embedding-3-large` or a [local model](#local-embedding-model) | Indexing and questions |
| [Chunk size (characters)](#chunk-size) | `parsing.reader_config["chunk_chars"]`, from 2000 to 20000 characters (default 5000) | Indexing and questions |
| [Chunk overlap (characters)](#chunk-overlap) | `parsing.reader_config["overlap"]`, from 0 to 1750 characters (default 250) | Indexing only |
| [Whole-page pictures](#whole-page-pictures) | `parsing.reader_config["full_page"]` (default off) | Indexing and questions |
| [Images and tables](#images-and-tables) | `parsing.multimodal`: off (default), on without enrichment, or on with enrichment | Indexing and questions |

Each control's help says what the setting does and what it costs. Nothing changes until you click **Save index settings**. The choices are saved to `saved_settings.json`, so the command line, `pdf-research-rebuild` and exhaustive search use them too. **Go back to the default index settings** removes them, with any [local embedding model](#local-embedding-model) and [local picture model](#local-picture-model).

When you save a change to one of these settings, the page warns that your settings no longer match the index, and lists each changed setting with its old and new value. To do this, the app writes the rebuild settings of the last index that holds PDFs to `last_index.json` in `INDEX_DIR`, whenever the page loads or `pdf-research-rebuild` finishes. The warning stays until you put the settings back, which brings back the old index, or build an index with the new settings, which **Rebuild the index** does from the page. Changing an answer setting never raises it.

### Embedding model

- PaperQA setting: `embedding`.
- Values: `text-embedding-3-small` (default), `text-embedding-3-large`, or a model set up under [Local embedding model](#local-embedding-model), which is listed here while it is in use.
- Cost and time: indexing with the large model costs about six times as much. A local model costs nothing but is usually slower. Each question is turned into numbers by the same model.

The model that turns text into numbers so passages can be found by meaning. The large OpenAI model can find passages the small one misses.

### Chunk size

- PaperQA setting: `parsing.reader_config["chunk_chars"]`.
- Values: 2000 to 20000 characters, in steps of 500. Default 5000 (PaperQA's default).
- Cost and time: the model reads whole passages, so larger chunks make each question cost more.

How long each stored passage of a PDF is. Smaller chunks make each passage more focused; larger ones keep more of the surrounding text together.

### Chunk overlap

- PaperQA setting: `parsing.reader_config["overlap"]`.
- Values: 0 to 1750 characters, in steps of 50. Default 250 (PaperQA's default).
- Cost and time: indexing only. More overlap means more passages to store for the same PDF.

How much text neighbouring passages share, so a sentence is not cut off between them.

### Images and tables

- PaperQA settings: `parsing.multimodal`, and `parsing.enrichment_llm` for enrichment.
- Values: Off (default), On without enrichment, On with enrichment.
- Cost and time: indexing is slower, and every question that finds a picture costs more. Enrichment adds a model call for every image and table while indexing, which is paid unless a [local picture model](#local-picture-model) is set.

Turn **Images and tables** on when the answers you need are in charts, diagrams, tables or slides rather than in the text. Leave it off for PDFs that are mostly text: it makes indexing slower and every question that finds a picture cost more, because the pictures are sent to the model with their passages. Enrichment is an extra model call (`parsing.enrichment_llm`, OpenAI's `gpt-4o` unless you set a [local picture model](#local-picture-model)) for every image and table while indexing, so a search can find them by what they show; without it they are found only through the text around them. The line under the control says which model describes pictures, and that they go to OpenAI if it is not a local one.

Pictures are drawn at 150 dots per inch (`parsing.reader_config["dpi"]`, set in `bootstrap.PICTURE_DPI`), twice as sharp as PaperQA's default, which leaves the text in a table hard to read. PaperQA does not name an index after this, so it is not a sidebar setting. If a figure cannot be cut out of a page, the app reads that PDF again with whole-page pictures instead of dropping its pictures.

Reading images and tables needs the `pypdfium2` package, which is installed with this project (`paper-qa-pypdf[media]`). An older install may lack it; the app will not save the setting until it is installed.

Pictures make questions slower as well as dearer: see [Speed limits](#speed-limits) for how they count against the rate limiter, and [The next-question estimate](#the-next-question-estimate) for typical times.

### Whole-page pictures

- PaperQA setting: `parsing.reader_config["full_page"]`.
- Values: on or off. Default off. It does nothing while images and tables are off.
- Cost and time: whole-page pictures are larger, so passages that carry them cost more to read, and exhaustive search is much slower.

**Whole-page pictures** decides what is cut out of each page. With it off, PaperQA's PDF reader keeps each picture stored in the PDF (photos, scanned pages, pasted-in charts) and each table with ruled lines as a separate picture. Charts and diagrams drawn with lines and shapes, and tables without lines, are missed. With it on, every page is kept as one picture, which catches everything at the cost of a larger picture for every page. The sidebar says the same under the Images and tables control.

### Settings you cannot change

The PDF folder (`PAPER_DIR` in `.env`), the PDF reader and whether the index keeps full folder paths are shown in **Library and index settings** but cannot be changed there. They are part of PaperQA's index name, so they are listed with the others. The PDF folder is the exception to the rule above: a folder that has only [moved](#when-the-pdf-folder-moves) keeps its index.

## Libraries

- PaperQA settings: `agent.index.paper_directory`, `agent.index.manifest_file` and `agent.index.index_directory`.
- Values: a name, a PDF folder and an optional paper list for each library. The first library is the setup in `.env` (`PAPER_DIR`, `MANIFEST_PATH`), named after its PDF folder.
- Cost and time: switching costs nothing. A new library's index is empty until you click **Rebuild the index**, which costs money for embeddings with an OpenAI model.
- Affects indexing, questions, exhaustive search, **Search previous answers** and the command line.

Every PDF in a library's PDF folder and in all of its subfolders, at any depth, is included (unless **Search subfolders** is off), so PDFs can stay spread over as many folders as they are now. A paper list narrows that to the PDFs it names, by their paths under the PDF folder.

**Library**, at the top of the sidebar, switches library. Everything on the page then follows the chosen library: the index banner and index name, the "not in the index yet" warning, **Rebuild the index** and its estimate, questions, exhaustive search and **Search previous answers**. The query process kept ready for the next question is restarted, so the next question searches the new library. The choice is kept, so a reload or the command line uses it too, unless the command is given [`--library`](#choosing-the-library). Switching, adding and removing are off while a rebuild or an exhaustive run is going or waiting to start.

**Add library** asks for a name, a PDF folder and an optional paper list, and switches to the new library. A name another library has (ignoring capitals), a name with `< > : " / \ | ? *`, a folder that doesn't exist or a paper list that doesn't exist is refused. **Remove library** takes the library in use off the list after a confirm step and switches to the first one left. It never deletes PDFs or index files, and adding it again with the same name and PDF folder uses its index again. The last library can't be removed.

Each library has its own index folder: `INDEX_DIR` for the first, so its existing index is used as it is, and `INDEX_DIR/libraries/<name>/` for the others. Building one library's index never adds PDFs to or removes them from another's. This matters because PaperQA doesn't name an index after its paper list: with one shared folder, switching paper lists would remove PDFs from the index on its next build. The answer settings, the library and index settings and the scope are shared by every library. Libraries are kept in `libraries.json` ([Files the app writes](internals.md#files-the-app-writes)).

### When the PDF folder moves

Moving a library's PDF folder, such as to another drive or computer, or renaming a folder above it, keeps the index: nothing is indexed again and nothing is paid. Move the whole folder, so each PDF keeps its path inside it, then tell the app where it is:

- **With only the `.env` setup** (there is no `libraries.json`): change `PAPER_DIR` in `.env` and restart the app.
- **With several libraries**: close the app, correct the library's `paper_dir` in `libraries.json` (and `paper_list`, if the list moved too), and start it again. In that file each `\` in a path is written `\\`.

If the index folder moves as well, change `INDEX_DIR` in `.env`, and each library's `index_dir` in `libraries.json`.

The app tells a moved folder from a different set of PDFs by looking for the PDFs the index holds:

- **More than half are in the new folder, at the same paths inside it**: the folder has moved, and the library keeps its index. If some are missing, the page says how many PDFs in the index are no longer in scope. Questions still search them, and the next rebuild removes them, so put them back first if you want to keep them. `pdf-research-rebuild` names them before its estimate.
- **Half or fewer are there**: it is a different set of PDFs, so it gets a new, empty index when you rebuild. The old index isn't touched, and is used again if you point the library back at its old folder. The page warns that the PDF folder no longer matches the index. A synced folder that is still downloading can look like this at first; wait until the PDFs are there and reload the page before you rebuild.

Only names and paths are compared, not what is in the PDFs. To keep two sets of PDFs apart, give each its own library.

## Which PDFs are searched

Open **Which PDFs are searched** in the sidebar to choose the scope of the index in use.

### Paper list

- PaperQA setting: `manifest_file`.
- Values: **Only the PDFs in the paper list** (`manifest.csv`; the default when the file exists) or **All PDFs in the folder**. The control is switched off while there is no paper list.
- Cost and time: PDFs that come into scope are indexed when you click **Rebuild the index**, which costs money for embeddings with an OpenAI model.
- Affects indexing, questions and exhaustive search.

When it indexes a PDF, PaperQA takes the PDF's citation from its row in the paper list, word for word, and names the document after it the way it names one after a citation it reads (`Bretag (2020) ...` becomes `Bretag2020`). A PDF whose row has no citation, or that has no row, has its citation read from its first pages by the answer model instead. A PDF already in the index keeps the citation it was indexed with, so changing a citation in the paper list only affects PDFs indexed afterwards.

A row whose PDF isn't in the PDF folder, because it was moved, renamed or deleted, is left out of the page's counts and doesn't make the index out of date. The page says how many such rows there are and lists them. Paths are given from the PDF folder and must match exactly, capitals included. If none of the listed PDFs is in the folder, the page offers no rebuild, because it would index nothing and remove every PDF the index holds. `pdf-research-rebuild` prints a `NOT IN FOLDER:` line for each such row and indexes the others. If none of the listed PDFs is in the folder, it stops and leaves the index as it is (see [When there are no PDFs to index](#when-there-are-no-pdfs-to-index)).

### Search subfolders

- PaperQA setting: `recurse_subdirectories`.
- Values: on (default) or off: whether PDFs in folders inside the PDF folder are searched.
- Cost and time: as for the paper list.
- Affects indexing, questions and exhaustive search.

### Saving the scope

Neither setting is part of PaperQA's index name, so changing one does not start a new index, and the [changed-settings warning](#library-and-index-settings) does not apply. PaperQA keeps the index and brings it into line with the new scope when you click **Rebuild the index**: it indexes the PDFs that came into scope, which costs money for embeddings with an OpenAI model, and removes the ones that left. Questions search the index as it is, so until that rebuild they still search the PDFs that left the scope and miss the ones that came into it. So these settings have a warning of their own, shown before anything is saved. When you click **Save scope** and the change would add or remove PDFs in an index that already holds some, the page says that it changes the index in use, gives how many PDFs the rebuild would add and remove and names the first few, and saves only when you click **Save the new scope**; **Cancel** saves nothing. PDFs that come into scope but are already in the index are listed separately, because they cost nothing. A change that adds or removes nothing, or one made while the index is empty, is saved at once.

After the scope is saved, the page counts only the PDFs in scope. It warns, and offers **Rebuild the index** on the page, while the PDF folder has PDFs in scope that the index does not list yet, or while the index holds PDFs that are no longer in scope (including PDFs deleted from the folder).

The choices are saved to `saved_settings.json`, so the page's counts, the rebuild, the command line, exhaustive search and the next-question estimate all use the same scope. They cannot be changed while a rebuild is running. Subfolders cannot be turned off while the paper list names PDFs only inside subfolders, because no PDF would be left to search. Nor can the scope be saved while the PDF folder is missing or can't be reached, or has no PDFs while the index does, because the page can't tell which PDFs the change would remove. A paper list that names PDFs inside subfolders ignores those rows while subfolders are off.

Pointing `MANIFEST_PATH` at a narrower manifest has the same effect: see [Which PDFs are in scope](internals.md#which-pdfs-are-in-scope).

## Local LLM setup

- PaperQA settings: `llm`, `summary_llm` and `agent.agent_llm`, with their model configs, which the app points at your local server.
- Values: OpenAI's `gpt-4o-mini` (default), or a model on Ollama or another server that speaks the OpenAI API.
- Cost and time: no cost for the answer model, but each question still pays a fraction of a cent for its embedding unless that is [local](#local-embedding-model) too. Local models are usually slower.

By default, answers are written by OpenAI's `gpt-4o-mini`. To use a model running on your own computer instead:

1. Install and start [Ollama](https://ollama.com), or another local server that speaks the OpenAI API, such as LM Studio, llama.cpp or OpenVINO Model Server (which can run models on a laptop's NPU). For a server other than Ollama, the address includes the server's API path, for example `http://localhost:1234/v1`; some servers use `/v3`.
2. Download a model that supports tool calling, for example `ollama pull llama3.2`.
3. In the app's sidebar, open **Local LLM setup**, choose the server type, and enter the server address and model name.
4. Tick **Turn off thinking** if the model [thinks before it replies](#small-or-slow-local-models).
5. Click **Check connection**. The app asks the server which models it has and tells you whether your settings are ready.
6. Click **Use this local model**. Settings are only saved if the check passes.

**Switch back to OpenAI** in the same panel removes the saved settings.

Each box and button in the panel has a **?** icon that explains it in plain words, and the panel lists how a local model differs from OpenAI.

The settings are saved in `local_llm.json` in the project folder, which Git ignores, and apply to the app, the CLI and exhaustive search.

Each request to a local model may take up to 10 minutes (OpenAI's are cut off after 60 seconds), and a failed request is retried up to 3 times. A slow computer can take minutes over one request when several are sent at once, and a shorter limit would cancel them and leave nothing to answer from.

> **Note**
> This changes only the model that reads passages and citations, plans searches and writes answers, so switching does not rebuild your index. Finding passages still uses OpenAI, and `OPENAI_API_KEY` is still needed, until you set up a [local embedding model](#local-embedding-model) too.

**Context length.** A model reads only as much text at once as its context length allows, and Ollama's default is too short for PaperQA's passages: it cuts the text without saying so. So the app asks Ollama for enough context (`num_ctx`) for your [chunk size](#chunk-size) and pictures, at least 8,192 tokens for answers. Other servers set it when they start, so set it there to at least that, and more for larger chunks. A [local picture model](#local-picture-model) needs about 16,000, because each picture is sent with up to 18,000 characters of page text, and a [local embedding model](#local-embedding-model) about a third of the chunk size in tokens.

### Small or slow local models

**Where to start.** If the model can plan its own searches, start with the **Balanced** quality preset, then set **Passages gathered** to 5 and **Speed limits** to **Low limits**, which sends fewer requests at once. In one test with a small model on a laptop, a question took about 7 minutes this way. With the app's defaults (10 passages, High limits) it took nearly 13 minutes and ran out of searching time. Fewer passages are quicker to read but can miss evidence. These were single runs, so treat the times as rough.

**When to use Fast.** Some small models, such as the 3B `llama3.2`, lose their way when they plan their own searches: the answer says there are no papers, or no answer is written. If that happens, choose the **Fast** quality preset, which runs PaperQA's steps in a fixed order, and keep **Low limits**. On a laptop without a graphics card, `llama3.2` gave a cited answer this way in about ten minutes, while the model-planned **Balanced** preset did not. Fast is only for models with this problem: some models do worse with it.

**Models that think before answering.** Some models think before every reply. PaperQA asks for a separate reply for each passage, so this can make each passage many times slower. Tick **Turn off thinking** in the panel to ask for replies without it: the app sends Ollama `think: false`, and other servers `enable_thinking: false` for the model's chat template. Leave it off for models that don't think. Some models or servers ignore the request; then turn thinking off on the server. For example, if the model's folder has a `chat_template.jinja` file with an `enable_thinking` default, change that default to false and restart the server. Downloading the model again undoes the change.

**The 500-second limit.** PaperQA stops searching after 500 seconds (`agent.timeout`) and then answers from what it has, so a slow model may give a weaker answer. Writing that answer takes extra time, so the whole question can take longer than 500 seconds.

**Citations.** A PDF with no citation in the [paper list](#paper-list) has its citation read by the answer model while indexing, one call for each PDF. A small local model is slow at this and can get the citation wrong, so give citations in the paper list where you can. It also keeps the rebuild's [time estimate](#the-rebuild-estimate).

**Text-only models.** Keep [Images and tables](#images-and-tables) off if the model only reads text, because pictures are sent to it with their passages.

## Local embedding model

- PaperQA settings: `embedding` and `embedding_config`.
- Values: none (default, so OpenAI is used), or an embedding model on Ollama or another server that speaks the OpenAI API.
- Cost and time: no cost. Indexing is usually much slower than with OpenAI; finding passages for a question takes a moment longer.

Open **Local embedding model** in the sidebar to index your PDFs and find passages without OpenAI:

1. Download an embedding model, for example `ollama pull qwen3-embedding:0.6b`. A model that writes answers usually won't do.
2. Choose the server type, and enter the server address and model name.
3. Click **Check embedding model**. The app checks that the server has the model, then has it embed a made-up passage as long as your [chunk size](#chunk-size), because a model that can't read a whole passage would leave the end of it unsearchable or stop the rebuild.
4. Click **Use this embedding model**. It is only saved if the check passes.
5. Click **Rebuild the index**. Numbers from two models can't be compared, so every PDF has to be indexed once with the new model.

Passages go to a local embedding model 4 at a time (`local_llm.EMBEDDING_BATCH_SIZE`; PaperQA sends 16), so a slow computer isn't given more than it can finish, and each request may take up to 10 minutes, retried up to 3 times.

PaperQA keeps a separate index for each embedding model, so the index you had stays as it was. **Use OpenAI as the embedding model** goes back to it without a rebuild, and the local index is kept for next time. The model can't be changed while a rebuild is running.

The details are saved in `saved_settings.json` with the [Embedding model](#embedding-model) setting. The app, the CLI, `pdf-research-rebuild` and exhaustive search all use them. PaperQA names the index after the model, not the server's address, so moving the same model to another address keeps the index.

## Local picture model

- PaperQA settings: `parsing.enrichment_llm` and `parsing.enrichment_llm_config`.
- Values: none (default, so OpenAI's `gpt-4o` is used), or a model that reads images on Ollama or another server that speaks the OpenAI API, for example `ollama pull qwen3-vl:2b-instruct`.
- Cost and time: no cost, but describing a picture can take minutes without a graphics card, and a library can hold thousands.

This model is only used when [Images and tables](#images-and-tables) is **On with enrichment**, to describe each picture while indexing. Set it up like the embedding model, in the **Local picture model** panel. **Check picture model** asks Ollama whether the model reads images; other servers are sent a small made-up picture.

Changing it does not start a new index. PDFs already indexed keep the descriptions they have, and PDFs indexed from then on get theirs from the new model.

A description is cut off at 1,024 tokens, about 750 words (`max_tokens`, set in `local_llm.PICTURE_REPLY_TOKENS`). PaperQA sets no limit of its own, and a small model can start repeating itself and keep writing: without the limit, one picture took up the server for an hour until the request timed out. A good description is far shorter. PaperQA sends all of a PDF's pictures at once, and a server without a graphics card describes them one at a time, so each request is given an hour (`local_llm.PICTURE_TIMEOUT_SECONDS`), waiting included.

Pictures also go to the model that answers questions, so with images and tables on, the model under [Local LLM setup](#local-llm-setup) must read images as well.

## Speed of local models

A local model can be a little slower than OpenAI or many times slower, depending on the computer and the model, so the app gives no time for one. As a rough guide for a computer without a separate graphics card:

- **A question** takes several minutes with a small model.
- **A rebuild** takes about a minute for each short paper, and several hours for a large library. Describing pictures adds the most: in one test, 3 short papers with 10 pictures took 42 minutes, about 4 minutes a picture. Try it first on a few PDFs, in their own [library](#libraries).

**Integrated graphics.** Ollama does not use most graphics built into a processor unless you ask it to, and they can be faster than the processor alone. Set the environment variable `OLLAMA_IGPU_ENABLE=1`, then quit and restart Ollama. On Windows, run this once in PowerShell:

```powershell
setx OLLAMA_IGPU_ENABLE 1
```

Then run `ollama ps` while a model is loaded: the **PROCESSOR** column says whether it is on the GPU. If it is slower or gives odd answers, set the variable to `0`.

## What is sent to OpenAI

The **Sent to OpenAI** line above the question box says what your next question and your next rebuild would send there, worked out from the models in use. It says **nothing** once every model you use is local. The rebuild's confirm step and `pdf-research-rebuild` say the same for the rebuild.

With a model server on another computer, the line also gives that server's address, because your text goes there.

Nothing needs an OpenAI key when every model is local. LiteLLM, which PaperQA uses to reach models, uses the list of model prices that comes with it, so nothing is downloaded, unless you set `LITELLM_LOCAL_MODEL_COST_MAP` to `False` (see [Environment variables](internals.md#environment-variables)). Then it downloads a public price list from GitHub, a request that holds none of your text.

## Research presets

**Research presets**, at the top of the sidebar, keeps the settings you use for a recurring piece of work under a name, so you can switch between workflows without setting everything again. The line under the heading names the preset that matches the settings in use, or says none does. Open **Save, use or change research presets** to:

- **Save** the settings in use: type a name under **Preset name** and click **Save preset**. A preset always holds the answer settings (quality preset, passages, sources, answer length, answer template, grounding and before-answer prompt). Tick **Include the library and index settings** to keep the embedding model, chunk size and overlap, whole-page pictures, images and tables and the picture model too, with the details of any local ones, and **Include the answer model** to keep whether answers come from OpenAI or the local model set up under **Local LLM setup**. Saving with the name of a saved preset replaces it.
- **Use** a saved preset: pick it under **Saved preset**, check the list of what it holds, and click **Use this preset**. Every setting it holds is put back. A setting you had not changed when you saved it goes back to PaperQA's default. The parts it does not include, and the speed limits, which follow your OpenAI account rather than the work, stay as they are.
- **Rename** a preset with **New name** and **Rename**, or click **Delete this preset**, which asks once more first (**Delete for good** or **Keep it**).

Presets are kept in `research_presets.json` in the project folder, which Git ignores. Each one holds your choices as they are saved in `saved_settings.json` and `local_llm.json`, so using a preset writes those files back, and the next question, the CLI and `pdf-research-rebuild` all follow it. A preset whose index settings differ from the ones in use means the PDFs have to be indexed again, so the panel says so before you use it, and the page then shows the [changed-settings warning](#library-and-index-settings) until you rebuild or switch back. Such a preset cannot be used while a rebuild is running. Change any setting afterwards and the preset no longer shows as in use.

### Import and export

To back presets up or use them on another computer, open **Import or export research presets**:

- **Export**: pick the presets under **Presets to export** (all of them to start with) and click **Export presets** to download `research-presets.json`. The file holds only the setting choices, the same PaperQA-backed values the presets keep: no API keys and no folder paths. A preset that uses a local model for answers, embeddings or pictures holds that server's address, which usually only works on this computer, so those details are left out unless you tick **Include local model addresses**. Without them, such a preset keeps whatever model is in use for that job where it is imported.
- **Import**: pick a file made with **Export presets** under **Presets file**. The whole file is checked before anything is saved: if it is not a presets file, or any preset in it has a name, setting or value this app cannot use, the panel lists every problem and imports nothing. Otherwise it lists the presets in the file and **Import presets** adds them to **Saved preset**. A preset with the same name as a saved one (ignoring capitals) is skipped unless you tick **Replace saved presets with the same name**. Importing only saves the presets; use one as usual to put its settings in place, which is when a preset with different index settings raises the changed-settings warning.

## Features

### Index name

Under the title, the page names the active index and the paper list in use. PaperQA names each index folder after a hash of its library and index settings, such as `pqa_index_1a2b...`, so to tell indexes apart, open **Active index details**, type a name in **Index name** and click **Save name**. The page then shows that name instead of the folder name: in the active index line, in the warning about changed settings, in the rebuild confirm step and in each answer's `Show settings used`. The folder name stays beside it, and the full folder path stays in **Active index details**. Names are saved to `index_names.json` in `INDEX_DIR`, keyed by folder name, so a name survives a restart and stays with its index: change a library or index setting and the page shows the other index's name, or its folder if it has none; put the setting back and the old name returns. Save an empty name to go back to the folder name. Two indexes cannot share a name.

PaperQA's hash includes the PDF folder's full path, so a moved folder would get a new, empty index. The app avoids that by naming a library's indexes after the folder they were first built from, and giving PaperQA that name (`agent.index.name`). Every index of the library, for any index settings, is then still found after a move, with its friendly name. No index file is renamed or copied. Changing an index setting still starts a new index, and changing it back still finds the old one. The folder is kept in `index_folders.json` in `INDEX_DIR`. See [When the PDF folder moves](#when-the-pdf-folder-moves).

### Rebuild the index

From the app, click **Rebuild the index**. The button appears at the top of the page whenever the index is out of date: it is empty, which includes having just saved new index settings, it is missing PDFs from the paper list, the PDF folder has PDFs it does not list yet, or some PDFs failed to index. It is always under **Library and index settings** in the sidebar as well, for when you have changed a PDF that is already indexed. Neither button is shown while the PDF folder can't be found (see [When the PDF folder is missing](#when-the-pdf-folder-is-missing)), or while it has [no PDFs to index](#when-there-are-no-pdfs-to-index).

Questions never index PDFs themselves: they search the index as it is, so a PDF added to the folder is not searched until the next rebuild. The page says how many PDFs in the folder are not in the index yet, and a question asked before there is any index is not run: the reply says there is no index for these settings yet and what to do, and it costs nothing and is not counted in **Usage**. The same goes for an index in which every PDF failed to index: the reply says there is nothing to search and points to the list of failed PDFs.

1. The page lists how many PDFs are in scope, the index that will be built, and a rough cost and time for the PDFs that will actually be indexed (see [The rebuild estimate](#the-rebuild-estimate)). PDFs already in the index are not counted. It warns when some PDFs are copies of one another (see [Identical PDFs](#identical-pdfs)).
2. Nothing starts until you click **Start paid rebuild**, or **Start rebuild** when only local models are used. The plan says [what the rebuild sends to OpenAI](#what-is-sent-to-openai). **Cancel** leaves everything as it was.
3. The rebuild runs the same code as `pdf-research-rebuild`, in its own process, with the library and index settings saved in the sidebar. PDFs already in the index are left alone; new ones, and ones that failed before, are indexed.
4. A progress bar shows how many PDFs are done. Questions and the index settings are switched off until it finishes, and the output goes to `rebuild.log` in `INDEX_DIR`. The index counts and warnings at the top of the page are hidden meanwhile, because the rebuild is changing them.
5. **Stop rebuild**, under the progress bar, ends the rebuild early (see [Stopping a rebuild](#stopping-a-rebuild)).
6. When it finishes, the page shows what the rebuild cost, how that compares with the estimate (see [Estimate against reported usage](#estimate-against-reported-usage)), the end of the log (**Show the end of the rebuild log**) and the new state of the index, and the warning about changed settings goes away. The cost is shown after a stopped or failed rebuild too, since the PDFs it started were paid for. It is also written at the end of `rebuild.log`, such as `Cost worked out from LiteLLM's price list: $0.0123 in all: embeddings $0.0021, describing images and tables $0.0102.`
7. The result stays on the page, with the time the rebuild started, until you click **Dismiss** under it or a new rebuild starts. Every browser tab shows the same result, so dismissing it in one removes it from the others the next time they are used. It shows only while its own library is in use: switch library and it is hidden, switch back and it returns. If you change the index settings, the result stays and names the index it was about. Restarting the Streamlit server clears it; `rebuild.log` and `rebuild.cost.json` keep the details until the next rebuild.

The rebuild carries on if you close the page, and a reloaded page picks its progress up again. Stopping the Streamlit server does not stop it, but the page then no longer follows it.

If PaperQA reports that a PDF is empty but the file opens normally, it may be image-only and need OCR before it can be indexed.

On Windows, writing the search index now and then fails with `Access is denied` on one of its new files. The rebuild then lets go of the failed writer, adds the PDFs not yet saved to a new one, and tries again, up to 5 times; each retry is a `Writing the index failed; trying again` line in the log. If the build still stops early, the log ends with how many PDFs are not indexed yet, `pdf-research-rebuild` exits with code 4, and the page says how many of the PDFs the index holds. Rebuilding again carries on from there.

A rebuild also repairs the index. A PDF that the index lists but holds no text for can't be searched, so the page and the estimate count it as not indexed, and the rebuild indexes it again, which costs the same as a new PDF. The log says how many there were. Search entries left behind by PDFs removed earlier, which can push other papers out of the results, are cleared at no cost. Both could be left by rebuilds before this was fixed, so if you have removed or moved PDFs in the past, run `pdf-research-rebuild` once to clear them, even if the page says nothing needs indexing.

#### When the PDF folder is missing

If the library's PDF folder doesn't exist or can't be reached, such as one on an unplugged drive or a synced folder that is offline, the page names the folder and offers no rebuild. `pdf-research-rebuild` prints the same message before the estimate and exits with code 5. Nothing is indexed and nothing is removed, so an index you already have stays as it is, and questions can still search it. Reconnect the drive or correct the folder, then reload the page.

#### When there are no PDFs to index

If the PDF folder is there but has none of the PDFs in the [paper list](#paper-list), or has no PDFs at all when no paper list is in use, such as a synced folder that hasn't loaded yet, the page says so and offers no rebuild. `pdf-research-rebuild` says so before the estimate and exits with code 6. Nothing is indexed and nothing is removed, because PaperQA would otherwise remove every PDF the index holds. Put the PDFs back, or correct the paper list or the folder, then reload the page. With **Search subfolders** off, only PDFs directly in the PDF folder count.

#### When PDFs disappear during a rebuild

PDFs on a synced or network drive can disappear while a rebuild runs. What happens depends on when:

- **One PDF, before it is read**: it is skipped, and the rest are indexed. The page lists the skipped PDFs, and `pdf-research-rebuild` prints a `SKIPPED:` line for each. A skipped PDF isn't counted as failed, counts as done in the progress bar, and is left out of the comparison with the estimate unless one of its calls was already answered. The exit code is 0, as when a PDF fails to index. If the PDF comes back, rebuild again to index it.
- **The whole PDF folder, while PDFs are being read**: the rebuild starts no more PDFs, saves those already indexed, and says how many are left. `pdf-research-rebuild` exits with code 7. The estimate is not compared, because the PDFs can't be read again to work it out for those that were indexed. Reconnect the drive and rebuild again to carry on.
- **PDFs, as the rebuild is starting**: a rebuild removes PDFs from the index when they are no longer in the folder. It removes only those that were already missing when it last checked the folder, just before indexing starts. If any more of the indexed PDFs are missing by the time PaperQA lists the folder, or none of the PDFs are left, it stops before removing or indexing anything. The page lists the PDFs that disappeared, and `pdf-research-rebuild` prints a `MISSING:` line for each and exits with code 8. If you deleted them, rebuild again to take them out of the index. If the whole folder has gone, it stops as it does [when the PDF folder is missing](#when-the-pdf-folder-is-missing).

An indexed PDF deleted after PaperQA has listed the folder stays in the index until the next rebuild. `rebuild.skipped.json`, beside `rebuild.log`, holds the names the page shows.

#### The rebuild estimate

The estimate makes no paid calls. It counts only the PDFs the rebuild will index: those the index does not list yet or holds no text for, and those that failed before and are still in scope.

- **Embeddings**: the app opens the PDFs locally, counts their pages and reads the text of the middle page of each, counting its tokens with the embedding model's own tokenizer, to work out how much text each PDF holds. PaperQA splits that text into passages of `chunk_chars` characters, each repeating the last `overlap` characters of the one before (see [Chunk size](#chunk-size)), and sends them all to the embedding model (`settings.embedding`). The cost is that many tokens at the model's price in LiteLLM's price list, or nothing for a local model.
- **Citations**: a PDF with no citation in the paper list has its citation read from its first three pages by the answer model, in one call (see [Paper list](#paper-list)). The estimate counts a call for each PDF that has no row in the paper list, or a row without a citation. Without a paper list every PDF's citation is read; with a local model the calls cost nothing.
- **Images and tables**: with images and tables on with enrichment, `parsing.enrichment_llm` is called once for each picture, with the picture and the text of the pages around it, which a short PDF has fewer of. The pictures are not counted in the PDFs: they are guessed from a typical page, 0.7 per page, as for [the next-question estimate](#the-next-question-estimate) (or one per page with whole-page pictures). The page says that this part is a guess, and it is usually by far the largest part.
- **Time**: about 30 seconds to start the rebuild process and to save and close the index at the end, plus, for each PDF, the time the app took to open it, about 1 second and 0.03 seconds a page for PaperQA to read it, embed it and save it, the citation call, and one round of picture descriptions with enrichment. The pages are timed at the rate measured in a rebuild, not from the page the app reads, which took it 3 to 6 times as long a page as PaperQA reading whole PDFs. PaperQA indexes `concurrency` PDFs at a time. The times were measured on a rebuild of 30 PDFs (606 pages) on a synced drive, which took 2 minutes and cost 2 cents; the estimate for it, with these times, comes to the same 2 minutes. The time is rougher than the cost: it depends on OpenAI's speed and on how busy the computer is. No time is given when a local embedding or picture model does part of the work, or when a local answer model has citations to read, because these figures don't apply to them.

A rebuild uses the copy of LiteLLM's price list that comes with LiteLLM, as the app and its questions do, unless `LITELLM_LOCAL_MODEL_COST_MAP` is set (see [Environment variables](internals.md#environment-variables)). Otherwise LiteLLM fetched the list from the internet once for every PDF, which on some networks took 20 seconds a PDF and made a rebuild about 3 times longer than its estimate.

Reading every page of a large library takes minutes (about 70 ms a page on a library of 120 PDFs on a synced drive), so the app reads PDFs for at most 5 seconds, from across the whole library in the same order each time, and assumes the rest are like them. It spends the first 3 seconds counting pages, from the page count each PDF records, because a library's few long books decide most of its length, and a sample that misses or catches one can be several times out. The rest goes on reading one page from as many PDFs as possible. A PDF that a synced drive must fetch first can take longer; the page waits at most 7 seconds and goes on with the PDFs read by then. The estimate is worked out once each time you click **Rebuild the index**.

Counting every PDF of a library of 120 took 3.4 to 6.4 seconds, even with the PDFs already fetched, so the first estimate may count only some of them. So each PDF's page count is kept in `page_counts.json` in `INDEX_DIR`, with the PDF's size and modification time, and the PDFs left uncounted are counted in the background once the estimate is shown. The next estimate takes the kept count of every unchanged PDF without opening it, and spends its time on PDFs it has no count for and on reading text. A PDF that has changed or been replaced is counted again, and a PDF that could not be opened is tried again next time. If the file is missing or cannot be read, the estimate starts again from nothing. The page says how many of the PDFs the estimate was worked out from; once every PDF has a count, it says it used the page counts of all of them, and how many were kept from earlier estimates.

#### Identical PDFs

PaperQA keys its index by path, so the same PDF in two folders is indexed, and paid for, twice. The estimate therefore looks for PDFs that are byte-for-byte the same, among all the PDFs in scope: those the [paper list](#paper-list) and **Search subfolders** let in, whether or not they are in the index yet. When there are any, the confirm step says how many are copies and how many of those the rebuild would pay for, and **Show the identical PDFs** lists each group with its paths, with the PDFs to be indexed apart from those already in the index. `pdf-research-rebuild` prints the same under the estimate. With no copies, nothing is shown.

The app never moves or deletes PDFs. To index each paper once, click **Cancel** and leave the copies out:

- with a paper list in use, keep one row for the paper and take the others out of the list; the files can stay where they are
- without one, keep one copy in the PDF folder and move the others somewhere else

If one copy is already in the index, keep that one: keeping another means paying for it. An indexed copy that you leave out is removed from the index by the next rebuild.

Only exact copies are found. The same paper downloaded twice can differ by a few bytes, and is then not reported. Empty files are left out, as they cannot be indexed.

Only PDFs with the same size as another are read, because a synced drive may have to fetch a PDF to read it. The comparison runs alongside the estimate and within the same 7 seconds. Any PDF not read by then is read in the background for the next estimate, and the page says that not every PDF was compared. It says so too when a PDF cannot be read. The result for each PDF read is kept in `pdf_hashes.json` in `INDEX_DIR`, with its size and modification time, so an unchanged PDF is not read again.

#### Estimate against reported usage

When a rebuild ends, the page and the end of `rebuild.log` compare the estimate with what each response reported, for embeddings, reading citations and describing images and tables, then in all. Three things are kept apart:

- **Estimated**: the estimate's tokens and cost for the PDFs the rebuild started. After a full run that is the estimate made before it; after a stop, a failure or a [skipped PDF](#when-pdfs-disappear-during-a-rebuild) it is worked out again for only the PDFs it started, which takes a few seconds and makes no paid calls. A PDF counts as started once PaperQA has finished reading it, or failed to, or once one of its calls has been answered; one that PaperQA cancels before any answer, when another PDF's error ends the build, is left out. PDFs already in the index are never in it.
- **Reported**: the tokens each response reported (`usage`: the prompt and reply tokens together) and how many calls were made, with the cost worked out from LiteLLM's price list from those tokens. A part with no calls says `no usage reported`, rather than 0.
- **Billed**: not known. OpenAI's responses don't include it, and the app has no access to OpenAI's billing. The estimate is never put in its place. With only local models, the line says nothing was billed.

Each line ends with how far the estimate's tokens are from the reported ones, as a share of the reported ones, such as `Embeddings: estimated 1,580,000 tokens ($0.0316), reported 1,509,134 tokens in 120 calls ($0.0302), 5% over`. The total compares the costs. The usage and the estimate are written to `rebuild.cost.json` with the cost.

#### Stopping a rebuild

Click **Stop rebuild** to end it early. This is a request, not a kill: the page writes a `rebuild.stop` file beside the log, and the rebuild process, which checks for it each time it is about to read a PDF, starts no more PDFs. PDFs already under way (as many as PaperQA's index concurrency setting allows at once) are finished, and PaperQA then makes its usual closing save of the index, so nothing already paid for is lost. That is why stopping can take a minute or two, and the page says `Stopping` until it has ended. Afterwards the page says whether the index can still be used and how many PDFs it holds, by reading PaperQA's own file list (`files.zip`), and the rebuild log ends with how many PDFs were not started, leaving out those already in the index. If none were left to start, the rebuild counts as finished, not stopped. A later rebuild carries on from there. The rebuild process is never killed, because PaperQA rewrites `files.zip` in place after committing the search index, and a kill in the middle of that write could leave the index damaged. A stop request still works if you close the page straight after clicking. If you end the rebuild process yourself, the page's note after the failed rebuild says whether the index can still be read.

#### From a terminal

```bash
cd ~/gitrepos/pdf-research-assistant
pdf-research-rebuild
```

Use the terminal command when:

- running the project for the first time and you want to build the index explicitly
- you add new PDFs and want to rebuild the index before querying again
- you want a terminal-only indexing run instead of using the app's button

It rebuilds the library last chosen in the app, or the one `pdf-research-rebuild --library "Module 2"` names, without changing the app's choice. It first prints `Library: <name>`; an unknown name lists the libraries and exits with code 2. An option it doesn't know, such as a mistyped one, stops it with a usage message and code 2 before anything starts. Then it prints the same [estimate](#the-rebuild-estimate) as the app's confirm step, under `Rough estimate before starting:`, then starts at once. On a clean rebuild, it is normal to see `Manifest PDFs: <n>` and `Indexed before run: 0` before indexing starts. At the end it prints `Indexed after run`, `Failed PDFs`, a `FAILED:` line for each PDF that could not be indexed, what the rebuild cost (`Cost worked out from LiteLLM's price list: ...`), counted from LiteLLM's cost tracking the same way questions count theirs, with embeddings and image and table descriptions given separately, and the same [comparison with the estimate](#estimate-against-reported-usage) as the app.

See [`windows-helper-commands.example.md`](../windows-helper-commands.example.md) for optional PowerShell commands that help check index build progress and troubleshoot rebuild issues on Windows. If you want a version with your own local paths ready to copy and paste, create `windows-helper-commands.md` from it.

### The next-question estimate

Just above the question box, `Next question:` gives a rough sense of what your next question will cost and how long it will take: `Fast`, `Balanced`, `Slower` or `Higher cost`, followed by a rough cost and time such as "roughly less than 1 cent, under half a minute". It is worked out from the settings the question will run with, including any values changed for the next question only, and changes as soon as you change a setting. Open **What this estimate is based on** for the details. It takes into account:

- how many passages are gathered: each one is read by the model, a batch at a time
- the most sources in the answer and the answer length: these set how much the answer model reads and writes
- the before-answer prompt: when one is set, it adds a call to the answer model before the answer
- the answer model: its price per token comes from LiteLLM's price list, the copy that comes with the installed LiteLLM (see [Environment variables](internals.md#environment-variables))
- the speed limits profile: how many passages are read at once, and whether the token limit holds the question back
- images and tables, from the index settings: when they are on, each passage is sent with the pictures from its pages, and these often cost more than the text. The number of pictures is a guess from a typical page, since counting them would mean reading the index. Whole-page pictures send one larger picture for every page, and the picture resolution makes each one larger or smaller. With `gpt-4o-mini` and images and tables on, a question usually shows `Higher cost`. With cut-out pictures it usually takes under a minute; with whole-page pictures two or three minutes, because each whole-page picture uses a large share of the token limit and passages wait their turn. With a lower speed limits profile it can take far longer, because each picture counts against the token limit by its size (see [Speed limits](#speed-limits)).

It also counts about 3 seconds to start the question (PaperQA is loaded beforehand, while you type), and the short calls PaperQA's agent makes to plan the search, about eight on average. When the model plans the search, the agent gathers evidence about three times on average, reading the passages again each time, so that is counted in the time too. With PaperQA's defaults a question usually takes under half a minute; with the **Fast** preset, about 10 seconds. A question that needs many searches can take a minute or more, and so can any question while the computer is busy. It is a rough guide, not a quote: the real figures depend on the question and on how many searches PaperQA decides to make. With PaperQA's defaults and `gpt-4o-mini` it shows `Balanced`. With a local answer model it shows `Local model` with no API cost, and no time, because the figures are based on OpenAI's speed. In Exhaustive mode it shows `Higher cost`, or `Local model` with a local one, and the run's own estimate appears after you ask.

### Answers

Each question runs in a fresh helper process so repeated questions in the same session start with clean query state. The page starts that process before you ask, so PaperQA is already loaded when the question arrives. Answers cite specific pages from your PDFs when available. Each answer in the chat includes:

- a `Copy answer` button that copies the full answer text to the clipboard (Windows only)
- a `Show source passages` expander with the retrieved evidence passages used for the answer
- an `Open chunk` button beside each source passage, which opens the chunk PaperQA retrieved for it: the chunk text, whether the answer cited it, its relevance score, and any images or tables stored with it. Images and tables only appear when the index was built with the `Images and tables` setting turned on.
- a relevance score under each source passage, out of 10. This is PaperQA's `Context.score`: the rating the summary model gave the passage for your question while summarising it, not a search similarity. Scores tend to bunch at 0 or 8 to 9, so use them as a rough guide to which chunk to open. Answers given before scores were kept, and passages PaperQA did not score, show none.
- a `Show settings used` expander listing the index the question searched and the settings that shaped the answer: the answer model, the quality preset (or `Custom`), how many passages were gathered, the most sources the answer may cite, the answer length, the passage summary length, the search steps, the answer template, the grounding mode, the before-answer prompt (or `Off`), and the speed limits profile. The values are read from the settings the query actually ran with, so they stay correct for older answers after you change a setting. A value changed for that question only is marked `This question only`. Exhaustive-search answers do not have this list.
- the question's cost. This counts every call the question made, including the embedding of the question that finds the passages, so a question answered by a local model still costs a fraction of a cent if OpenAI does the embedding. A cost that would round to `$0.0000` shows as `less than $0.0001`, here, in **Search previous answers**, in exhaustive search results and in **Total cost this session**. A question that fails shows what it spent before failing under the error, such as the embedding of the question or model calls made before a timeout, and that is added to **Total cost this session** too.

Text the answer puts in quote marks is checked against the full text of the chunks the question read. The answer model sometimes puts its own wording in quote marks, which would read as a direct quote from the PDF. A quote of four or more words that is not found word for word in any of those chunks loses its quote marks and is followed by `(paraphrase, not a direct quote)`, so the words stay but no longer look quoted. The check ignores case, spacing, line breaks, words hyphenated across lines, curly or straight quote marks and other punctuation; an ellipsis (`...`) or a `[bracketed insertion]` in a quote may stand for any text, as long as the parts either side are found in that order in one chunk. Shorter quotes, such as a quoted term, are left alone. The marked text is what the chat, `Copy answer`, the command line and **Search previous answers** show. A quote found in a chunk the question read but not the one the answer cites is still left as a quote. Exhaustive search checks its quotes its own way (see [Exhaustive search](#exhaustive-search)).

The answer model cites passages by PaperQA's ids, such as `pqac-0ed33f3f`, which PaperQA turns into source names like `(Lang2021 pages 2-4)` and lists under References. The model sometimes writes an id a character short or long, such as `pqac-0ed33f3`, which PaperQA does not recognise. Such an id is treated as the one passage whose id it starts (or, when too long, starts with): it shows as that passage's name, the passage is marked cited under `Show source passages`, and its source is listed under References. An id that matches no passage or several, or is under four characters after `pqac-`, is removed, as PaperQA removes made-up ids, and may leave an empty `()`.

If PaperQA stops without writing an answer, the reply says so instead of being blank: "No answer was written: PaperQA stopped before writing one", with PaperQA's own reason, and suggests trying again, asking another way, or gathering more passages.

The **Usage** part of the sidebar shows the number of questions and the total cost this session, and **Clear chat**.

### Search previous answers

Every answer to a Query-mode question, from the app or the CLI, is kept on disk so you can find it again after the chat is cleared or the app restarts. Open **Search previous answers** above the chat, type a few words under **Words to look for** and click **Search**. Up to 10 matching answers are listed, best match first, under the search box. Each shows its question, when it was asked, the index it used and its cost, then the answer with its **Show source passages** (including **Open chunk**) and **Show settings used**, just as it looked under the question. **Clear search results** puts them away.

The search looks for whole words in the questions and answers (so `paper` does not find `papers`), ranks answers that contain more of the words, or rarer ones, first, and understands `AND`, `OR` and `NOT` in capitals. It makes no API calls, and it does not change the PDF index, the chat or the next question.

Answers are kept in PaperQA's own index of past answers, the `answers` folder in `INDEX_DIR`, in the same form PaperQA's `pqa ask` uses, so `pqa search -i answers`, pointed at the same index folder, finds them too, and answers saved by `pqa ask` into that folder show up in the app (without a date, passages or settings, which only this app records). Answers from every index are kept together, and each says which index it came from. **Clear chat** does not remove them; delete the `answers` folder to start again, or delete one answer as below. The pictures shown under **Open chunk** are kept once each in `answers/pictures`, however many answers showed them, so answers from an index with whole-page pictures stay small; answers kept before this change carry their pictures inside them and still show them. If a picture has been deleted from that folder, **Open chunk** says it could not be shown. Exhaustive-search reports are kept in `exhaustive_runs/` instead and are not searched. If an answer cannot be kept, for example because the disk is full, it is still shown, with a line saying it could not be kept for searching. A save that fails for a moment, as can happen on Windows when another program briefly holds the index files, is tried again a few times first.

PaperQA names each kept answer's file after its text, so two answers with exactly the same text (such as `I cannot answer.`) share one file, and only the later one is found.

To delete one answer, such as a wrong, test or private one, click **Delete this answer** under it, then **Delete for good** (or **Keep it** to leave it). The answer is taken out of PaperQA's index of answers, so neither the app nor `pqa search -i answers` finds it again, and the search runs again straight away, so the results and the count of answers searched show what is kept now. Pictures kept only for that answer are removed from `answers/pictures`; pictures another kept answer shows stay. Answers with exactly the same text share one file, so they are deleted together, and the confirm step says how many other answers that is. A delete that fails, for example because Windows or another program is holding the index files, says why and leaves the answer kept; try again in a moment. If the answer is deleted but one of its own files (its stored answer, PaperQA's list of kept answers, or a picture) is held open by another program, the app says the answer is deleted and which files were left in the `answers` folder, where nothing finds or shows them. A search that cannot open the index, for the same reason, says so rather than suggesting the search words were wrong. Deleting makes no API calls and does not change the PDF index.

### Exhaustive search

Normal queries are search-first: PaperQA picks candidate papers, ranks the top chunks, and caps the sources in the answer, so a relevant paper can be missed without warning. Exhaustive search checks every chunk of every paper in scope instead, which suits searching for ideas across a whole library.

Query mode stays the default. To use exhaustive search:

- In the Streamlit UI, choose `Exhaustive` under `Search mode` in the sidebar.
- In the CLI, run `pdf-research --exhaustive`.

Before each run you see the paper count, any papers that cannot be searched, the estimated cost, and the estimated time. With a local model it gives no API cost and no time. Nothing is spent until you confirm: click **Run paid search** in the app (**Run search** with a local model), or type `yes` in the CLI. Afterwards you see the actual cost, the runtime (in seconds for a run under a minute) and where the report is saved, and the app offers **Download report** and **Show full report**.

Each run saves its output in a new folder under `exhaustive_runs/`:

- `report.md` is the readable report: evidence grouped by paper with page references, strongest first
- `results.jsonl` holds each paper's result, including the full chunk text, and is saved as each paper finishes
- `summary.json` holds the run totals
- `run.log` holds any helper output

Every paper in scope appears in the report with a status:

| Status | Meaning |
| --- | --- |
| Relevant evidence found | At least one chunk was judged relevant |
| Possible misses only | Chunks were rejected, but they keep mentioning the topic, so check them |
| No relevant evidence | Every chunk was checked and rejected |
| Incomplete | Some chunks could not be checked, and none were judged relevant |
| Not processed | The run stopped early, usually after repeated failures |
| Failed to index, Not indexed, Unreadable | The paper could not be searched |

A failed request or rate limit is never reported as "no relevant evidence".

A possible miss is a chunk scored 0 that names one of the question's topic words at least 5 times and is not a reference list. Words found in more than a quarter of the run's chunks don't count, because they are the subject of the whole collection rather than of the question: in a teaching collection, "teacher enthusiasm and student learning" checks only "enthusiasm". Runs of fewer than 20 chunks count every topic word. General question words such as "study", "research" and "literature" never count.

> **Important**
> Exhaustive search is more thorough than a normal query, but it can still misjudge relevance. A model scores each chunk, so it can reject something relevant or accept something that is not. On an index built without images and tables, scanned pages and figures are not searched; with them on, each chunk is sent with the pictures and tables from its pages, which the model may read less reliably than text. Quotes are marked verified or not verified, and a quote marked not verified may still be genuine, so check it against the PDF. Treat the report as a list to review, not a conclusion.

Exhaustive search reads the saved index and never builds it, so run `pdf-research-rebuild` first. Its speed comes from the **Speed limits** profile in the sidebar; pick a lower profile if your OpenAI account has lower limits. If the index was built with images and tables on, each passage is sent with its pictures, which count against the token limit by their size, so a run with whole-page pictures is much slower. The plan counts the pictures saved with each passage and includes them in its cost and time. Passages wait their turn for as long as it takes rather than failing and being listed as not checked.

### Command line

```bash
cd ~/gitrepos/pdf-research-assistant
pdf-research
```

Type a question at the prompt to search your indexed PDFs and return a cited answer with page references. Type `quit` to exit. The end of the input works the same way, so questions piped in need no `quit` line.

After each answer the CLI prints what the question cost, in the same format as the app: `Cost: $0.0012`, or `Cost: less than $0.0001` when a local model answered and only OpenAI's embeddings were paid for. When you type `quit`, it prints how many questions you asked and their total cost:

```text
Question (or quit): What do the papers say about sleep and memory?

Sleep supports memory consolidation (Walker 2017 pages 3-5) ...
Cost: $0.0124

Question (or quit): quit

Questions asked this session: 1. Total cost: $0.0124
```

A question that fails prints its error, then a cost line with what it spent before failing, and that cost is added to the total. If there is no index for the settings in use, the question is not run or counted, and the CLI gives the `pdf-research-rebuild` command that builds one. It does the same when every PDF in the index failed to index. If the query helper crashes without reporting anything, there is no cost line and the question adds nothing to the total. If the answer could not be kept for searching later, a note under the cost line says why. With `--exhaustive`, each run reports its own actual cost instead, as described under [Exhaustive search](#exhaustive-search), and there is no session total.

#### Choosing the library

The CLI first prints the library it is using, such as `Library: Module 2`. Without `--library` that is the library last chosen in the app. `pdf-research --library "Module 2"` (capitals don't matter) uses another library for this run, for questions and with `--exhaustive`, and leaves the app's choice as it is. `pdf-research --list-libraries` lists the libraries, marking the one last chosen in the app. An unknown name prints that list and exits with code 2. An option it doesn't know, such as a mistyped one, stops it with a usage message and code 2. A question on the command line does too: type it at the prompt instead. See [Libraries](#libraries).

The CLI uses the settings saved in the sidebar and the local LLM setup. Like the Streamlit app, it runs each question in a fresh helper process so repeated questions start with clean query state, started while you type the question. Each answer is kept for **Search previous answers** in the app.
