# LLM Fine-Tuning Dataset Builder & QA Pipeline

Turns raw help-desk transcripts and knowledge-base articles into a clean,
de-duplicated, leakage-free **chat-format JSONL** dataset for instruction tuning,
with a generated dataset card, charts, and a schema validator (CLI + FastAPI).

All data in this repository is **synthetic**, written for a fictional
consumer-electronics brand ("Voltana"). No real customers, brands or scraped content.

## The client problem

A support team wants to fine-tune a model on its own chat logs and help articles.
The raw export is messy:

- greetings, sign-offs and "one moment please" filler in almost every agent turn
- e-mail addresses, phone numbers and order numbers in customer messages
- the same conversation exported twice, plus copies with tiny edits
- toxic customer messages, agent refusals, non-English chats, one-word turns
- a few intents (battery, connectivity) dominate, rare intents get drowned out
- naive random splits leak near-identical examples from train into test, so eval scores look better than they are

## The solution

A deterministic Python pipeline (`ftdata/`), one stage per concern:

| Stage | What it does | Module |
|---|---|---|
| Ingestion | Reads raw transcript / article JSONL, reports bad lines with line numbers | `text.py` |
| Normalization | NFKC, HTML unescape + tag strip, whitespace collapse, greeting/closing removal | `text.py` |
| PII scrub (minimal) | Regex placeholders `[EMAIL]`, `[PHONE]`, `[ORDER_ID]`, `[NAME]` | `text.py` |
| Segmentation | Each customer turn -> next agent turn, with up to 2 prior exchanges as history; articles -> Q/A | `text.py` |
| Quality filters | length, English heuristic (stopword ratio x ASCII share), toxicity word list, refusal patterns, filler/boilerplate responses | `filters.py` |
| Exact dedup | SHA-1 over canonicalised prompt + response | `dedup.py` |
| Near dedup | MinHash (128 perms, NumPy) + LSH banding (32 bands) on word 5-shingles; each candidate re-checked with exact Jaccard >= 0.8; union-find clusters | `dedup.py` |
| Diversity sampling | TF-IDF (1-2 grams) + k-means (k=20); round-robin across clusters to a budget, most typical first | `diversity.py` |
| Grouped, stratified split | Groups = same conversation OR paraphrase family (Jaccard >= 0.6); whole groups go to train/val/test, stratified by category | `split.py` |
| Augmentation | Paraphrases user prompts for under-represented categories, **train split only**, inheriting the source group | `augment.py` |
| Token counting | Approximate (chars/4 blended with word pieces), for budgeting | `text.py` |
| Schema validation | Every output line checked: roles, order, alternation, non-empty content, no extra keys | `schema.py` |
| Dataset card | Markdown with funnel, reasons, coverage, splits, tokens, validation, limitations | `card.py` |
| Charts | Funnel, length distributions, cluster coverage (PNG) | `charts.py` |

Augmentation backends share one interface:
- `OfflineParaphraser` (default): deterministic rule-based rewrites, no network. Used by tests and the demo.
- `AnthropicParaphraser`: calls the Claude Messages API through the official `anthropic` SDK
  (model `claude-opus-5-5`, low effort, refusal handling). Optional; enable with `--llm`.
  It is unit-tested only against a fake client.

### Architecture

```
data/raw/*.jsonl
   │  ingest → normalize → PII scrub → segment
   ▼
pairs ──► filters (length · language · toxicity · refusal · boilerplate)
   ▼
exact dedup ──► MinHash/LSH near dedup ──► TF-IDF + k-means diversity sampling
   ▼
group assignment (conversation ∪ paraphrase family) ──► stratified group split
   ▼
train-only augmentation ──► chat JSONL + schema validation ──► stats.json, DATASET_CARD.md, docs/*.png
```

Output line format:

```json
{"messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}],
 "metadata": {"id": "T00004-0", "conversation_id": "T00004", "source": "transcript",
              "category": "audio", "group_id": "G00004"}}
```

## How to run

```bash
python3 -m pip install -r requirements.txt

# full demo: regenerate synthetic data, build, charts, metrics
python3 scripts/run_demo.py

# or step by step
python3 -m ftdata generate --out data/raw --n 700
python3 -m ftdata build --raw data/raw --out output --budget 400 --charts docs
python3 -m ftdata validate output/train.jsonl        # exit code 1 on any invalid line

# validation API
uvicorn ftdata.api:app --port 8000
curl -F "file=@output/train.jsonl" http://localhost:8000/validate

# tests
python3 -m pytest -q
```

Optional LLM paraphrasing (makes paid API calls): `pip install anthropic`, authenticate with
`ant auth login` (or set `ANTHROPIC_API_KEY`), then `python3 -m ftdata build --llm`.

## Measured demo results

From `python3 scripts/run_demo.py` on the bundled synthetic data (700 transcripts,
49 articles, seed 7). Numbers are copied from `docs/demo_metrics.json` /
`output/stats.json`.

| Stage | Remaining | Removed |
|---|---|---|
| Segmented pairs | 1263 | |
| Length filter | 1155 | 108 (104 prompts too short, 4 responses too short) |
| Language filter | 1118 | 37 |
| Toxicity filter | 1088 | 30 |
| Refusal filter | 1062 | 26 |
| Boilerplate filter | 1039 | 23 |
| Exact dedup | 628 | 411 |
| Near dedup (MinHash/LSH) | 524 | 104 (in 67 clusters) |
| Diversity sampling (budget 400) | 400 | 124 |

- **Coverage:** all 20 k-means clusters kept; normalised cluster entropy 0.9773 -> 0.994;
  largest cluster share 8.78% -> 5.5%.
- **Splits:** train 396 (321 original + 75 augmented), val 40, test 39; 202 groups.
- **Leakage:** 0 groups and 0 identical texts shared between splits (with and without augmented rows).
- **Schema validation:** 475 / 475 lines valid, 0 errors.
- **PII:** 266 placeholder substitutions.
- **Size (approximate tokens):** train 46,671, val 4,319, test 4,460; mean 117.9 tokens per train example.
- **Runtime:** 3.59 s for generate + build on the build machine (single run, not a benchmark).
- **Tests:** 53 pytest tests pass.

Most of the exact-duplicate removal (411) comes from follow-up questions such as
"How long does that usually take?" that receive the same canned answer in many
conversations, plus duplicated export rows.

![Filter funnel](docs/filter_funnel.png)
![Length distributions](docs/length_distributions.png)
![Cluster coverage](docs/cluster_coverage.png)

## Honest limitations

- **No live LLM call was made** and **no model was fine-tuned**. The Anthropic adapter is
  tested with a fake client only; downstream model quality from this data is unmeasured.
- The source data is template-generated, so it is far less varied than real logs and the
  filter hit rates above reflect the noise rates the generator injects.
- Language and toxicity checks are heuristics (stopword ratio, a small word list), not classifiers.
- PII scrubbing is intentionally minimal; real data should go through a dedicated redaction step first.
- Token counts are estimates, not a real tokenizer.

## Project layout

```
ftdata/          pipeline package (text, filters, dedup, diversity, split, augment, schema, card, charts, api, cli)
scripts/         run_demo.py
data/raw/        synthetic input JSONL
output/          train/val/test JSONL, stats.json, DATASET_CARD.md
docs/            PNG charts + demo_metrics.json
tests/           pytest suite
```
