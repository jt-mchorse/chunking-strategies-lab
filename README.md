# chunking-strategies-lab
> Empirical comparison of chunking strategies (fixed, recursive, semantic, late-chunking, structure-aware) on retrieval and downstream RAG faithfulness.

![CI](https://github.com/jt-mchorse/chunking-strategies-lab/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## What this is

Chunking is the choice in a RAG pipeline that hides in plain sight. The
embedder gets the credit, the reranker gets the blame, and the chunker
quietly throws away half the signal — by splitting answers across
boundaries, by glomming unrelated paragraphs together, or by ignoring
the document's own structure. `chunking-strategies-lab` runs five
common strategies (fixed-size, recursive, semantic, late-chunking,
document-structure-aware) on the same corpus, the same queries, and the
same embedding model — so the strategy choice is the only variable left
to compare.

Four surfaces ship today: the pinned substrate ([#1]) — five
hand-authored technical articles (`data/corpus/*.md`) plus twelve
verbatim-snippet retrieval queries (`data/queries.jsonl`) and a fixed
embedding model (`sentence-transformers/all-MiniLM-L6-v2`); the five
chunking strategies ([#2]); the retrieval metrics matrix ([#3]); and
the comparison notebook ([#4]). The runtime layer is exposed through a
small Python API: `load_corpus()`, `load_queries()`, an `Embedder`
Protocol with a dep-free `HashEmbedder` reference plus a
`MiniLMEmbedder` adapter behind an `[sbert]` extra, the five
`Strategy` implementations, and `evaluate_strategy()` over the
matrix.

See [`docs/setup.md`](docs/setup.md) for the full substrate spec and
the change protocol — any edit to a corpus document, a query snippet,
or the embedding model invalidates downstream benchmark numbers and
requires a deliberate revisit of D-002.

[#1]: https://github.com/jt-mchorse/chunking-strategies-lab/issues/1
[#2]: https://github.com/jt-mchorse/chunking-strategies-lab/issues/2
[#3]: https://github.com/jt-mchorse/chunking-strategies-lab/issues/3
[#4]: https://github.com/jt-mchorse/chunking-strategies-lab/issues/4

## Architecture

```
data/
├── corpus/*.md          ← 5 hand-authored technical articles (MIT)
└── queries.jsonl        ← 12 verbatim-snippet queries against the corpus

chunking_lab/
├── corpus.py            ← load_corpus()
├── queries.py           ← load_queries()
├── validate.py          ← #37: validate_queries() — collecting-mode lint for data/queries.jsonl
├── embedder.py          ← Embedder Protocol + HashEmbedder + MiniLMEmbedder
└── strategies/          ← #2: 5 chunking strategies, common Strategy interface
    ├── __init__.py      ← Chunk + LateChunk + Strategy Protocol
    ├── fixed.py         ← FixedSizeStrategy (sliding window + overlap)
    ├── recursive.py     ← RecursiveStrategy (separator-hierarchy split)
    ├── semantic.py      ← SemanticBoundaryStrategy (cosine-peak split)
    ├── late.py          ← LateChunkingStrategy (chunks + doc-blended vectors)
    └── structure.py     ← StructureAwareStrategy (markdown-heading split)
```

**Golden data is linted for invisible characters**, because a corrupted golden
row does not fail — it publishes. The matched fields (`id`, `expected_doc`,
`expected_snippet`) are compared by exact or substring match, so one character
that is invisible in an editor and survives `str.strip()` flips a published
`recall@k` or `snippet-hit@k` from `1.000` to `0.000` while the validator reports
the file CLEAN — indistinguishable from an honest "this strategy retrieved
nothing relevant". The rule covers the Unicode **format** category (`Cf`:
zero-width space, BOM, word joiner, soft hyphen — #162) and the **control**
category minus the characters `str.isspace()` recognises (`Cc`: NUL, BEL, ESC,
DELETE, the C1 block — #171). A snippet spanning a newline is still legal: that
was the reason `Cc` was excluded wholesale, and it is exactly as wide as
*newline*, so the ten whitespace controls stay accepted and the other 55 do not.
It also covers Unicode's `Default_Ignorable_Code_Point` property, which is not a
general category: besides the `Cf` characters above it holds the variation
selectors (U+FE0F follows any emoji pasted from a chat), U+034F, the Hangul
fillers and reserved code points (#344). `unicodedata` does not expose the
property, so the ranges are committed in `chunking_lab/queries.py`, extracted
from `DerivedCoreProperties.txt` for Unicode 14.0.0 through 17.0.0, where they
are identical.

Whitespace at the start or end of an `id` or an `expected_doc` is refused as
well (#348). `str.strip()` is used only to ask whether a field is empty, so
`"01_hnsw.md "` passed it, and the rule above leaves whitespace alone: one
trailing space on every `expected_doc` validated clean and published
`recall@5` `0.000` where the committed file gives `0.917`. A padded `id` got past
the duplicate check the same way. Both fields are compared for equality, so the
loader raises and the validator reports `edge_whitespace_<field>`; neither
strips the value. `expected_snippet` and `question` are not covered: a snippet
is a substring of chunk text and may begin or end with a space or a newline.
`question` is deliberately outside the rule — it is only ever embedded, never
compared, and a directional mark is legitimate inside RTL question text.


See **[`docs/architecture.md`](docs/architecture.md)** for the integrated comparison flow, per-layer detail across all four shipped layers (substrate #1, strategies #2, metrics matrix #3, comparison notebook #4), and the design decisions behind each one (D-002…D-021).

## Strategies (#2)

Five chunking strategies, each in its own module under
`chunking_lab/strategies/`, sharing one Protocol so the metrics matrix
(#3) iterates them uniformly:

| Strategy | Module | What it does | Returns |
|----------|--------|--------------|---------|
| `FixedSizeStrategy` | `fixed.py` | Sliding-window over chars with overlap | `Chunk[]` |
| `RecursiveStrategy` | `recursive.py` | Recursive split on a hierarchy of separators | `Chunk[]` |
| `SemanticBoundaryStrategy` | `semantic.py` | Embed sentences, split at cosine-distance peaks | `Chunk[]` |
| `LateChunkingStrategy` | `late.py` | Chunks + vectors blended with document embedding | `Chunk[]` (or `LateChunk[]` for vectors) |
| `StructureAwareStrategy` | `structure.py` | Markdown-heading-bounded sections | `Chunk[]` (with `title` + `heading_level` metadata) |

```python
from chunking_lab import (
    HashEmbedder, FixedSizeStrategy, SemanticBoundaryStrategy, load_corpus,
)

docs = load_corpus()
embedder = HashEmbedder()
for strategy in (FixedSizeStrategy(chunk_chars=600),
                 SemanticBoundaryStrategy(embedder=embedder)):
    chunks = strategy.chunk(docs[0].text, source_doc_id=docs[0].filename)
    print(f"{strategy.name}: {len(chunks)} chunks")
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

# Verify the substrate is reachable:
python -c "
from chunking_lab import load_corpus, load_queries, CANONICAL_EMBEDDING_MODEL
docs = load_corpus()
qs = load_queries()
print(f'corpus: {len(docs)} docs ({sum(d.char_count for d in docs)} chars)')
print(f'queries: {len(qs)}')
print(f'embedding model: {CANONICAL_EMBEDDING_MODEL}')
"

# Tests + lint:
pytest && ruff check . && ruff format --check .

# Real-embedding work (issue #3) will additionally need:
pip install -e '.[sbert]'
```

## Retrieval metrics matrix (#3)

`scripts/run_matrix.py` runs all 5 strategies over the pinned corpus +
query set, computes **recall@k** and **snippet-hit@k** (the
answer-faithfulness proxy, D-008), and writes one JSON per strategy
plus `results/summary.md`. Single command:

```bash
# Hermetic / CI: dep-free HashEmbedder. Numbers reflect plumbing, not
# real retrieval quality — the disclosure is in results/summary.md.
python scripts/run_matrix.py                    # regen scratch (gitignored)
python scripts/run_matrix.py --canonical-out    # refresh tracked canonical fixtures

# Honest numbers: same script, real embedder.
pip install -e '.[sbert]'
python scripts/run_matrix.py --embedder minilm
```

Default output is timestamp-prefixed `{stamp}__<strategy>.json` and
`{stamp}__summary.md` — those filenames are gitignored regen scratch
and can be deleted freely. `--canonical-out` writes
`canonical__<strategy>.json` and (overwrites) `results/summary.md`,
which are the **tracked** fixtures that
`tests/test_summary_snapshot.py` locks. Refresh those when (and only
when) the matrix needs to move:

```
results/
  canonical__fixed-size.json
  canonical__recursive.json
  canonical__semantic.json
  canonical__late-chunking.json
  canonical__structure-aware.json
  summary.md
```

Each JSON file is the `RetrievalRun.to_json()` shape: per-strategy
metadata, per-query retrieved-doc rankings, per-rank snippet-hit flags,
and the aggregate recall/snippet-hit at each k. On top of that,
`run_matrix.py` writes one more key, `run_at`: the run's UTC start time,
which the notebook uses to find the newest run. `RetrievalRun.from_json`
ignores it. `summary.md` is the
markdown table consumers paste into a blog post or PR description.

**Honest disclosure.** The dep-free `HashEmbedder` produces vectors
that are effectively random per text — the runner *works*, but the
absolute recall numbers it reports are mostly base-rate. The whole
matrix is meaningful only against a real embedder; the markdown
summary explicitly warns about this when run in CI mode. Strategies
differentiate cleanly under `--embedder minilm`; that's how the
operator captures the real curve for `docs/benchmarks.md`.

## Benchmarks / Results

The retrieval matrix runner ships here. Real numbers from
`--embedder minilm` against the pinned corpus + queries land in
`docs/benchmarks.md` when the operator runs them — per the
no-fabricated-benchmarks rule, the README doesn't quote a curve until
that file exists.

### Comparison notebook

[`notebooks/comparison.ipynb`](notebooks/comparison.ipynb) renders the
current `results/` set into three charts — **recall@k**,
**snippet-hit@k** (the answer-faithfulness proxy from
[D-008](MEMORY/core_decisions_human.md)), and **wall-clock latency** per
strategy — plus an honest takeaways section that calls out exactly what
the loaded embedder *can* and *cannot* support claims about. The
loader picks the most recent JSON per strategy, so re-running the
matrix and committing the new files automatically refreshes the next
notebook render. The notebook ships with executed outputs so reviewers
see the charts without installing jupyter.

Install + regenerate:

```bash
pip install -e '.[notebook]'
python scripts/run_matrix.py                      # fills results/ (hash embedder)
jupyter nbconvert --to notebook --inplace --execute notebooks/comparison.ipynb
```

(Use `python scripts/run_matrix.py --embedder minilm` after
`pip install -e '.[sbert]'` for honest quality numbers.)

## Demo

```bash
bash scripts/capture_demo.sh
```

The capture script ([#17], `scripts/capture_demo.sh`) drives two
surfaces end-to-end on a fresh clone with no API key and no network:
`python scripts/run_matrix.py --results-dir <tmp>` walks all five
strategies against the pinned corpus + queries with `HashEmbedder` and
prints `recall@5 / snippet-hit@5 / wall_clock` per strategy live; then
the same run's `<ts>__summary.md` is cat'd so the viewer sees the same
five-row markdown table that `results/summary.md` ships. JT records
the 60-second GIF/video over the script's stdout; CI runs it with
`CAPTURE_PACE_SECONDS=0` (and pins the surface outputs in
`tests/test_capture_demo_smoke.py`) so the demo can't bitrot.

The capture uses `HashEmbedder` for tempo and hermeticity, and so does
the committed `results/summary.md` (its header says which embedder made
it, and that a HashEmbedder run is not a quality comparison). Real
cross-strategy numbers come from the operator running
`python scripts/run_matrix.py --embedder minilm` after
`pip install -e '.[sbert]'` (D-002, D-003); none is committed yet, and the
demo banner prints the committed summary's embedder rather than assuming
one (#228).

[#17]: https://github.com/jt-mchorse/chunking-strategies-lab/issues/17

## Why these decisions

See [`MEMORY/core_decisions_human.md`](MEMORY/core_decisions_human.md).

## License

MIT.
