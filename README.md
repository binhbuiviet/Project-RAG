# kb-sync

Pulls a Zendesk help center into clean Markdown and keeps a **Gemini File Search** store
(Gemini's managed vector store) in sync every day, so a support bot can answer from it with citations.

## What it does

1. **Scrape** all 399 articles through the public Zendesk Help Center API (paginated), convert
   the HTML to Markdown (headings, lists, tables, code blocks kept; nav, "Related Articles" and
   scripts removed; links made absolute; video embeds kept as links). Each file
   `articles/<id>-<slug>.md` starts with `# Title`, `Article URL:` and `Last updated:`.
2. **Upload via API** with `upload_to_file_search_store`, a fixed chunking config and
   `custom_metadata` (`article_id`, `content_hash` = SHA-256 of the Markdown, `updated_at`,
   `article_url`). The first load logged `Uploaded 399 files, ~908 chunks (estimate)`.
3. **Daily delta:** re-scrape, read every document's metadata from the store, and compare hashes:
   `added / updated / skipped / removed`. An update uploads the new version, then deletes the old one.
   Removed articles are deleted only after a full scrape, and only if they are ≤ 10% of the store.
   The job ends with one JSON line and exits 0, or 1 if anything failed.

## Run locally (Python 3.12)

```bash
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
# copy .env.sample to .env and set GEMINI_API_KEY (or API_KEY)
python -m kb_sync.file_search    # once: creates the store and logs FILE_SEARCH_STORE_NAME=... for .env
python main.py                   # first run uploads everything (~70 min); later runs only the delta
python ask.py "How do I add a YouTube video?"   # needs GEMINI_MODEL, e.g. gemini-3.5-flash-lite
pytest                           # 90 offline tests with a fake Gemini client: no key needed
```

## Run with Docker

```bash
docker build -t kb-sync .
docker run --rm -e API_KEY=... -e FILE_SEARCH_STORE_NAME=fileSearchStores/... kb-sync main.py
```

Runs once and exits 0. Non-root user; no secrets in the image (`.dockerignore` is an allowlist).

## Daily job and logs

GitHub Actions ([daily.yml](.github/workflows/daily.yml)) runs at 01:00 UTC (plus a manual
"Run workflow" button): it builds the image and runs it with the secret `GEMINI_API_KEY` and the
variable `FILE_SEARCH_STORE_NAME`, then shows the JSON result as the run's summary.

- **Job logs:** <https://github.com/binhbuiviet/Project-RAG/actions/workflows/daily.yml>
  (GitHub shows logs and summaries to signed-in users only).
- Example run: [#50612985462](https://github.com/binhbuiviet/Project-RAG/actions/runs/50612985462), `added=0 updated=0 skipped=399`.

Why GitHub Actions: free, built-in scheduler, secrets and a run history, with Docker on the runner.
The runner is thrown away after each run, which is fine: the state lives in the store's metadata.

## Chunking

Gemini File Search offers fixed-size chunking only, so I chose **512 words with a 50-word overlap**.
Measured on the 399 articles: 512 words keeps ~83% of heading sections whole (256 keeps ~62%), so
procedures are rarely split; 99% of list steps are ≤ ~51 words, so the overlap keeps a step that
sits on a cut intact, for only +5% chunks. Chunk counts are estimated offline with Gemini's unit
(whitespace words), since the API does not report them.

## The assistant: why `ask.py`

Google AI Studio's chat UI cannot attach a File Search store, so `ask.py` is the assistant: one
`generate_content` call with the brief's system prompt (verbatim) and the File Search tool. The
model's link style varies, so the script also prints up to 3 `Article URL:` lines from the response's
grounding metadata (taken from `article_url`, so even mid-article chunks are cited correctly).

![ask.py answering "How do I add a YouTube video?"](assets/answer.png)

Another question, with 3 sources: 

![answer-multiple-source.png](assets/answer-multiple-source.png)

## Cut or limited

- Heading-based chunks with a "Title › Section" header, and a retrieval evaluation (256 vs 512
  words on ~20 questions): cut for time.
- No web chat UI; `ask.py` only.
- RAG answers "how do I…" questions well, but not "list everything": the model sees only the top chunks.
- `pytest` is installed in the image too (no separate dev requirements).
- GitHub disables scheduled workflows in public repos after 60 days without activity.
