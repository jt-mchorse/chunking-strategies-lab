# Session History (human-readable)

Chronological log of work sessions. Most recent first below the divider.

---

## 2026-05-19 — Issue #13: snapshot test for comparison.ipynb cell sources
**Duration:** ~30 min · **Branch:** `session/2026-05-19-1520-issue-13` · **PR:** #14

- Refactored `notebooks/_build_notebook.py` to expose `build_notebook() -> NotebookNode` as a pure function; `main()` is now `build_notebook()` + `nbformat.write(...)`. The refactor makes the build script callable from tests without writing tempfiles or shelling out.
- Added `tests/test_build_notebook_snapshot.py` (11 tests, parametrized per cell): reads the committed `comparison.ipynb`, builds a fresh `NotebookNode`, asserts cell count + each cell's `(cell_type, source.rstrip())` matches in order. Outputs, `execution_count`, and notebook metadata are intentionally ignored — `test_notebook_executed_outputs_exist` already covers output presence, and pixel content + env-dependent metadata aren't worth locking. `pytest.importorskip("nbformat")` keeps base CI green when the `[notebook]` extra isn't installed.
- Drive-by fix: updated `_LOAD_CELL`'s final `print()` call to the multi-line shape already on disk in `comparison.ipynb`. The committed notebook had been ruff-formatted after the original build, so the snapshot test caught this drift on its first run; rather than reformat the notebook (which would also strip executed outputs), I updated the source script to match.
- Tamper-verified by editing `_INTRO` to add ` TAMPER`; cell-0 assertion fired with the regen hint before any rebuild, then reverted to green.

**Why this work, this session:** Third snapshot test in this repo's lineage after `test_summary_snapshot.py` and `test_metrics.py`'s fixture-locked rows. The portfolio's "no fabricated benchmarks" rule generalizes to "no silent drift between an authoring artifact and its rendered output"; the `_build_notebook.py` → `comparison.ipynb` pipeline was the last unguarded surface in this repo. Also surfaced and corrected a real drift the snapshot caught on first run.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Both this repo's authoring surfaces (`results/summary.md` renderer, `_build_notebook.py` build script) are now drift-locked against their committed artifacts. Continue the multi-issue loop into the next portfolio repo (vector-search-at-scale is next in §8, but it has only a low-priority demo issue — pick another zero-issue repo or work the demo issue's capture-script subset).

## 2026-05-19 — Issue #11 (cont.): un-block PR #12 by tracking canonical fixtures
**Duration:** ~30 min · **Branch:** `session/2026-05-18-1939-issue-11`

- Root cause of PR #12's CI failure (7 failed in `tests/test_summary_snapshot.py`) was the `results/` line in `.gitignore` — the 5 strategy JSONs and `summary.md` that the snapshot test reads were never on the branch. Test ran in CI, got an empty `results/` directory, and failed with "Missing committed result JSONs for strategies: [...]. Found: []."
- Fix: `.gitignore` now ignores `results/*` but un-ignores `results/summary.md` and `results/canonical__*.json`. Renamed the existing five files from a timestamped prefix (`20260516T162215__`) to `canonical__` so they're caught by the negation rule and tracked from now on. The snapshot test's `*.json` glob and `split("__")` parsing both still work.
- Added `--canonical-out` flag to `scripts/run_matrix.py` so the canonical fixtures can be refreshed with one command. Default behavior (no flag) writes timestamp-prefixed JSONs **and** a timestamp-prefixed summary so the regen scratch can't accidentally clobber the tracked `summary.md` (a footgun I noticed during testing — fixed it before committing).
- Updated the two integration tests in `test_metrics.py` that exercised the old default behavior to use `--canonical-out`, and added one new test asserting the default path writes only timestamped scratch (zero tracked filenames).
- README Quickstart now documents both paths.

**Why this work, this session:** PR #12 is the existing work for #11, blocked on CI. Fixing on the same branch keeps the snapshot test and its fixtures in one PR.

**Open questions / blockers:** None. CI rerun should be green now.

**Next session:** Whatever Phase A selection produces next; this branch should merge once CI lands.

## 2026-05-14 — Issue #1: pin the shared substrate
**Duration:** ~50 min · **Branch:** `session/2026-05-14-1435-issue-01`

- Committed five hand-authored Markdown technical articles to
  `data/corpus/` (MIT) covering HNSW, RRF, Anthropic prompt caching,
  evaluation-harness design, and async LLM pipelines. Multi-paragraph,
  structurally varied — chunking strategies will visibly differentiate.
- Committed 12 verbatim-snippet queries to `data/queries.jsonl`. Each
  query's `expected_snippet` is literal text from its `expected_doc`,
  and a test (`test_each_expected_snippet_is_verbatim_in_its_document`)
  is the gate that prevents the corpus and queries from drifting apart.
- Pinned `sentence-transformers/all-MiniLM-L6-v2` as
  `CANONICAL_EMBEDDING_MODEL`. Ships an `Embedder` Protocol with a
  dep-free `HashEmbedder` (matched to 384-d so strategies tested under
  it transfer to the real embedder) and a `MiniLMEmbedder` adapter
  behind the `[sbert]` optional extra.
- `docs/setup.md` documents the full substrate + the change protocol
  (any corpus/query/model edit invalidates downstream numbers and
  requires a deliberate revisit of D-002).
- 18 tests, 92% coverage on `chunking_lab/`. Real CI (ruff +
  pytest matrix py3.11/3.12).
- Two decisions recorded: D-002 (the substrate pin itself, the issue's
  explicit acceptance criterion) and D-003 (real embedder behind the
  optional extra, dep-free reference for CI).

**Why this work, this session:** Issue #1 is the gate for #2 and #3 —
without a pinned substrate, the strategy comparison numbers in #3
aren't reproducible.

**Open questions / blockers:** None.

**Next session:** Issue #2 — the five chunking strategies, each
exposing `chunk(text, **opts) -> list[Chunk]` against this substrate.

## 2026-05-15 — Issue #2: Implement 5 chunking strategies
**Duration:** ~75 min · **Branch:** `session/2026-05-15-1810-issue-02`

- Shipped `chunking_lab/strategies/`: shared `Strategy` Protocol (D-004), `Chunk` dataclass with offsets (D-005), `LateChunk` for the late-chunking output shape (D-006).
- Five standalone strategy modules: `fixed.py` (sliding window + overlap), `recursive.py` (separator-hierarchy split with greedy merge), `semantic.py` (embedding-boundary cosine-peak split with min/max chunk caps), `late.py` (chunks + document-blended vectors via configurable `document_weight`), `structure.py` (markdown-heading-bounded sections with title metadata + per-section size cap).
- 29 new hermetic tests + 18 from #1 = 47/47 passing. Acceptance criteria from #2 all met: common interface (`Strategy.chunk`), per-strategy unit tests, runtime sanity-check across the 5-doc corpus.
- `__init__.py` re-exports all new strategy classes alongside the substrate.
- README "Strategies (#2 · this PR)" section with the 5-row table + a use snippet.

**Why this work, this session:** Strategies are the central deliverable of this repo; without them the substrate from #1 is just static data. Locking the `Strategy` Protocol shape and the `Chunk` offset contract now lets the metrics matrix (#3) iterate strategies uniformly without re-tokenizing.

**Open questions / blockers:** None. Real per-strategy quality numbers (recall@k, faithfulness) are deferred to #3 since they need real-embedder runs and the metrics-matrix harness; this PR ships the runtime sanity-check (every strategy completes the corpus in under 5 seconds on CI).

**Next session:** Issue #3 (retrieval metrics matrix) is the natural sibling — iterates the strategies over the substrate and emits recall@k + faithfulness numbers per strategy.

## 2026-05-16 — Issue #3: Retrieval metrics matrix
**Duration:** ~40 min · **Branch:** `session/2026-05-16-0429-issue-3`

- Shipped `chunking_lab/metrics.py`: `evaluate_strategy(strategy, corpus, queries, embedder, ks)` returns a `RetrievalRun` with per-query results + recall@k and snippet-hit@k aggregates (D-007 — pure functions, no SQLite, same shape as llm-eval-harness's `diff-json`). Late-chunking is routed through `chunk_with_vectors()` so its blended document vectors are used directly; everything else embeds chunk text with the evaluator's embedder. Documented constraint: late-chunking's embedder must match the evaluator's embedder for the cosine scores to be meaningful.
- D-008 frames snippet-hit@k as the answer-faithfulness proxy: structural (substring match against retrieved chunks), not semantic (LLM judge). LLM-judge faithfulness belongs downstream in eval-harness; this layer ships the cheap, hermetic, dep-free proxy.
- `scripts/run_matrix.py` is the single-command runner: builds all 5 strategies, calls `evaluate_strategy` for each, writes `results/<timestamp>__<strategy>.json` per strategy plus `results/summary.md` aggregating the matrix. Defaults to `HashEmbedder` (dep-free, CI-safe); `--embedder minilm` opts into the real one via the `[sbert]` extra. The summary markdown carries an explicit disclosure when in CI mode: numbers reflect plumbing, not retrieval quality. Per the no-fabricated-benchmarks rule.
- 9 new tests in `tests/test_metrics.py`: required-fields presence, per-query shape correctness, recall-math against a forced-routing stub strategy, snippet-hit short-circuits on no-substring queries, empty-corpus edge case, late-chunking routes through its own vectors, JSON round-trip schema stability, run_matrix script writes one JSON per strategy + summary.md, summary.md contains the HashEmbedder disclosure when applicable. Suite total: 56/56 pass; ruff lint+format clean.
- README: new "Retrieval metrics matrix (#3 · this PR)" section with the single-command recipe + the honest CI-vs-real disclosure. Benchmarks section explicitly says no curve quoted until `docs/benchmarks.md` exists from a real run.

**Why this work, this session:** #3 is the last load-bearing piece of chunking-strategies-lab. With it, the repo's v0.1 story is complete: substrate (#1) + 5 strategies (#2) + matrix evaluator (#3) + honest framing about what numbers are real and which require operator action.

**Open questions / blockers:** None. Real recall numbers per strategy require an operator's `[sbert]` install + a few-minute run; nothing engineering can do about that without burning carbon-irrelevant API budget on a model that runs locally for free anyway.

**Next session:** Either #4 if filed (no current open issue beyond #3) or move to a different repo.

## 2026-05-17 — Issue #4: Comparison notebook + wall-clock metric
**Duration:** ~70 min · **Branch:** `session/2026-05-16-2319-issue-4`

- Extended `RetrievalRun` with a `wall_clock_ms` field (D-009): `evaluate_strategy` now wraps the full chunk + embed + retrieve pipeline in `time.perf_counter()` and reports total milliseconds. The latency a downstream consumer sees if they swap in this strategy on this corpus + embedder. Default `0.0` keeps backward compat with pre-D-009 JSONs. `run_matrix.py` surfaces the column in `summary.md` and the per-strategy log line.
- Deleted the old `20260515*` results JSONs (no wall_clock_ms) and re-ran the matrix, committing fresh `20260516T162215__*.json` files with the new field. Real numbers from the HashEmbedder run: fixed-size 20ms, recursive 19ms, semantic 75ms (3× the others — 84 chunks vs. ~30), late-chunking 22ms, structure-aware 19ms. These latency numbers are *real* because chunking + cosine retrieval is real work even with HashEmbedder; only the quality numbers carry the embedder caveat.
- Shipped `notebooks/comparison.ipynb`, built programmatically from `notebooks/_build_notebook.py` (uses `nbformat` + `textwrap.dedent` so the Python source stays reviewable, and the `.ipynb` JSON is regenerable). Three matplotlib charts: recall@k grouped bars across strategies (chart 1), snippet-hit@k grouped bars (chart 2 — the D-008 answer-faithfulness proxy), wall-clock-ms single-bar chart with value labels (chart 3). Markdown cells frame the embedder caveat above the charts and the honest takeaways below. The committed notebook ships with executed outputs (rendered chart PNGs inline) via `jupyter nbconvert --to notebook --inplace --execute` so reviewers see the artifact without installing jupyter.
- D-010 records the `[notebook]` extra: `matplotlib + jupyter + nbformat`, parallel to D-003's `[sbert]`. Base install stays dep-free; the matrix runner works without the notebook; `test_notebook.py` uses `pytest.importorskip("nbformat")` so base CI without extras still passes.
- 7 new tests: 1 in `tests/test_metrics.py` asserting `wall_clock_ms` is recorded and positive (and round-trips through `to_json`), and 6 in `tests/test_notebook.py` covering committed-file presence, nbformat validation, ≥3 `plt.show()` cells (acceptance criterion), takeaways + honest-numbers disclosure, results-loader correctness against the real `results/` directory, and presence of executed outputs on the committed notebook. Suite 63/63 pass; ruff lint+format clean.
- README "Comparison notebook" subsection under Benchmarks/Results with the embedded link + three-step regenerate command (install extras, re-run matrix, re-execute notebook).

**Why this work, this session:** Issue #4 was the only open issue in this repo and lives naturally on top of #3's `RetrievalRun` shape. Closing it with a programmatically-built notebook (rather than a hand-edited `.ipynb`) means the comparison surface is itself versioned as code — future strategy additions or metric changes regenerate the notebook deterministically. Adding `wall_clock_ms` to `RetrievalRun` was the smallest possible change that satisfied the third-chart acceptance bullet without sprawl.

**Open questions / blockers:** None. Real-quality charts wait for an operator's `[sbert]` install + `--embedder minilm` run; the notebook automatically picks up new results on the next nbconvert.

**Next session:** Loop to a different portfolio repo per the multi-issue session prompt. The natural next is `vector-search-at-scale` (next in build sequence among untouched repos) or `python-async-llm-pipelines`.

## 2026-05-18 — Issue #9: Architecture doc covers all 4 shipped layers
**Duration:** ~20 min · **Branch:** `session/2026-05-18-1540-issue-9` · **PR:** [#10](https://github.com/jt-mchorse/chunking-strategies-lab/pull/10) (ready)

- Rewrote `docs/architecture.md` so every shipped layer (#1 substrate, #2 five strategies, #3 metrics matrix, #4 comparison notebook) has its own section with prose, a mermaid diagram of its own slice, D-NNN references back to MEMORY (D-002 through D-010), and a "composes with" line. Integrated diagram at the top is all-green and now includes the notebook + the wall-clock-ms axis (D-009).
- README Architecture stub got a one-line update so it stops saying "shipped vs pending" — points at the now-real doc.
- Mermaid hygiene: every label with parens is fully double-quoted, matching the lint applied to llm-cost-optimizer (#13) and rag-production-kit (#17) architecture docs earlier this session.

**Why this work, this session:** Every original priority:high issue is closed; the comparison notebook (#4) shipped on 2026-05-17. The architecture doc was the most visible remaining §1 quality-bar gap — it still labelled #2, #3, and the strategies as :::pending. Filling that gap is the cleanest move toward v0.1.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Pick up the next zero-open-issue repo in §8 build sequence (python-async-llm-pipelines), or wait for the in-flight architecture-doc PRs across the portfolio to merge first.

## 2026-05-18 — Issue #11: snapshot test for `results/summary.md`
**Duration:** ~15 min · **Branch:** `session/2026-05-18-1939-issue-11`

- Added `tests/test_summary_snapshot.py` (7 tests). The headline test loads all five committed `results/*.json` files, reconstructs `RetrievalRun` instances in strategy-build order (fixed-size, recursive, semantic, late-chunking, structure-aware), calls `scripts.run_matrix._render_summary`, and asserts byte equality with the committed `summary.md`. Per-strategy parametrized loader tests guard against schema drift in `RetrievalRun`.
- `summary.md` was previously generated by `_render_summary` but not test-locked — a future tweak to the renderer (column order, decimal places, formatting) would silently desync the committed table from what the script produces.
- Failure messages name the regen command. Verified the failure path by tampering one cell (fixed-size recall@1 `0.333` → `0.999`); the snapshot fired with the regen hint visible.
- Total tests: 70 (was 63).

**Why this work, this session:** Fourth snapshot test landed today across the portfolio (cost-optimizer for `docs/savings.{json,md}` + README, prompt-regression-suite for `docs/regression_demo.html`, rag-kit for the README rewriter table, now chunking-lab for `results/summary.md`). Handoff §10 commits the portfolio to "no fabricated benchmarks"; snapshot tests are the structural enforcement.

**Open questions / blockers:** None — PR ready for review.

**Next session:** All four "benchmark/demo-output-vs-committed-doc" gaps surveyed this session are now closed across the portfolio. Future portfolio sessions can focus on shipping the still-pending live-API integrations or layered features.

## 2026-05-20 — Issue #15: lock chunking_lab public surface
**Duration:** ~20 min · **Branch:** `session/2026-05-20-0321-issue-15`

- Added `tests/test_public_surface.py` (8 test items) and `__version__ = "0.0.1"` on `chunking_lab`. Five axes: semver, all-bound-non-None, all-matches-imports (relative-import AST filter), README quickstart union across both quoted snippets (lines 74 and 94 → six unique names), and one anchor per re-exported submodule. `metrics` deliberately excluded from the anchor list — dotted-path-only by design.
- Tamper-verified three axes: bad version, drop `"Document"` from `__all__`, alias-rename `CANONICAL_EMBEDDING_MODEL as EM_MODEL` (fires bound-and-non-none + README-quickstart simultaneously).
- Full suite 90/90 (was 82; +8 new).

**Why this work, this session:** Sixth strike of the portfolio-wide public-surface hygiene pattern. The README quotes two separate import snippets and the strategy class table (5 names); the union of all three is fully covered by `__all__` ↔ imports + the six-name README test + the `strategies` anchor.

**Open questions / blockers:** None — PR ready for review.

**Next session:** Apply the pattern to `python-async-llm-pipelines` and the Python example in `mcp-server-cookbook`.

## 2026-05-21 — Issue #17: 60-second demo capture script
**Duration:** ~22 min · **Branch:** `session/2026-05-21-1916-issue-17` · **PR:** #18

- Added `scripts/capture_demo.sh` driving the two surfaces — `python scripts/run_matrix.py --results-dir <tmp>` walks all five strategies against the pinned corpus + queries with `HashEmbedder` and prints `recall@5 / snippet-hit@5 / wall_clock` per strategy live, then the same run's `<ts>__summary.md` is cat'd. Per-run tempdir trapped on EXIT/INT/TERM. Full runtime is ~0.2s — fits 60 seconds with banners and recording pauses.
- Added `tests/test_capture_demo_smoke.py` (3 tests) that runs the script with `PACE=0` in CI and asserts: all five strategy names appear in the matrix-step output; `recall@5=` / `snippet-hit@5=` / `wall_clock=` keys each appear ≥5 times; the summary markdown header signature matches what `test_summary_snapshot.py` locks separately; every strategy has a data row in the rendered summary; script exists and is executable.
- README "Demo" section replaces the `*60-second demo pending — depends on issues #2 and #3.*` placeholder with one paragraph framing the two surfaces plus the HashEmbedder-vs-MiniLM distinction. 93/93 tests pass, ruff clean.

**Why this work, this session:** Seventh repo (out of twelve) to land the `scripts/capture_demo.sh` pattern this week — closing the last unchecked item on the six-item v0.1 quality bar for this repo. The repo had zero open issues at session start, so the issue itself was filed against the §2 quality-bar gap before any code.

**Open questions / blockers:** None. The capture is hermetic so it can be re-recorded any time without coordination.

**Next session:** Continue the multi-issue loop on the remaining stale repos (vector-search-at-scale, python-async-llm-pipelines, agent-orchestration-platform, etc.). The `[demo]` capture issues already filed on those repos at `priority:low` are the obvious next round.

## 2026-05-22 — Make the silent late-chunking footgun fail loud (#19, D-011)

**Duration:** ~30 min. **Issue:** [#19](https://github.com/jt-mchorse/chunking-strategies-lab/issues/19). **PR:** TBD.

`evaluate_strategy` shipped with a documented but unenforced constraint: when the strategy is `LateChunkingStrategy`, the strategy's own embedder (used to compute chunk vectors with document-level blending) and the runner's `embedder` (used to embed queries) must produce vectors in the same space. The metrics.py docstring even warned about it — but a constraint that fails silently is a footgun, not a constraint. The example failure mode is `LateChunkingStrategy(embedder=HashEmbedder())` paired with `evaluate_strategy(..., embedder=MiniLMEmbedder())`: cosine between hash-space chunk vectors and MiniLM-space query vectors is meaningless, so the recall@k curve out the other side *looked* plausible but was garbage. For a repo whose pitch is "every published shootout hides something; this one doesn't", a silent numerical-quality bug in one of the five strategies is the credibility leak.

The fix is small and conservative. `evaluate_strategy` now calls `_check_late_chunking_embedder_consistency` before any work, which compares `_embedder_model_name(strategy.embedder)` to `_embedder_model_name(runner_embedder)` and raises a clear `ValueError` on mismatch. The check uses model name, not Python identity — so two `HashEmbedder()` instances both report `HashEmbedder` and pass through correctly; only a real embedder-space disagreement trips it. Four tests cover the surface: two-`HashEmbedder` pass case, mismatched-name fail case, non-late-strategy unaffected, and the error message names both `LateChunkingStrategy` and `D-011` so the operator finds the rationale fast.

Why prioritized: the existing comparison notebook and the matrix runner both happen to construct the strategy with the runner's embedder, so the bug was latent — but it's exactly the kind of thing an outside reader would step on the first time they wired up the lab against a real embedder, which is the explicit handoff path for honest numbers (`pip install -e '.[sbert]'`). Open questions / followups: an explicit `allow_mismatch=True` opt-out would let a curious caller deliberately probe what happens — filed as a backlog idea but not opened as an issue; YAGNI for now.

## 2026-05-23 — README drift fix + snapshot lock (#23)

**Duration:** ~25 min. **Issue:** [#23](https://github.com/jt-mchorse/chunking-strategies-lab/issues/23). **PR:** [#24](https://github.com/jt-mchorse/chunking-strategies-lab/pull/24).

This was the **last portfolio repo without a README snapshot/hygiene lock** — verified against 11 sister repos this session. Authoring the lock surfaced four real drift sites in README.md: a pre-shipping `This PR pins the substrate...will share` paragraph at L19; an architecture-doc-summary line at L41 citing `D-002…D-010` (D-011 added 2026-05-22 was omitted); and two `## Section (#N · this PR)` headers at L59 and L109.

Rewrote the four sites. The lock test contributes one novel pattern to the portfolio: an **active-decision-range upper-bound test** that anchors the README's `D-002…D-NNN` citation to the highest non-superseded `D-NNN` in `MEMORY/core_decisions_ai.md`. A future D-012 landing without the README updating fails this test loud with a regen hint. Tamper-verified three ways.

**Why this work, this session:** Sixth issue in the night sweep. The combination of arch-doc lock (PR #22) + this README lock brings this repo to the same hygiene posture as the rest of the portfolio.

**Open questions / blockers:** none. **Portfolio-wide:** architecture-doc lock and README lock are both now at 12-of-12 coverage.

## 2026-05-24 — Issue #25: `run_matrix.py --strategy` filter

**Duration:** ~20 min. **Issue:** [#25](https://github.com/jt-mchorse/chunking-strategies-lab/issues/25). **Branch:** `session/2026-05-24-0344-issue-25`.

`scripts/run_matrix.py` always ran all five strategies and always wrote five JSONs. There was no way to iterate on one strategy (e.g. tuning `SemanticBoundaryStrategy`'s threshold) without re-running and re-writing the other four — and under `--canonical-out`, a single-strategy iterative run would silently clobber the other four canonical files that `tests/test_summary_snapshot.py` pins.

`--strategy fixed-size|recursive|semantic|late-chunking|structure-aware` filters the strategies list before the eval loop. The names match each strategy's `.name` attribute and the `canonical__<name>.json` file convention so there's only one identifier in the surface area. When the filter is set, the script skips the summary.md write entirely — a single-row summary would invalidate the snapshot lock and would be misleading next to the canonical five-row aggregate. That "no summary when filtered" rule is what keeps the filter from being a one-way decision.

Six new tests pin the contract: filter writes only the chosen strategy's JSON, other canonical files in the same dir are not clobbered (test pre-seeds them with sentinel bytes and re-reads after the run), no summary lands in either the default or `--canonical-out` mode, the unfiltered path still writes all five + summary (regression guard), and `argparse`'s `choices=` rejects unknown strategy names with exit 2.

**Why this work, this session:** Sixth issue in the night-session multi-issue loop. Parallel to `rag-production-kit` #32's `--suite` filter landed earlier this session — same dev-iteration shape, different orchestrator.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue to build-sequence #7 (`vector-search-at-scale`).

## 2026-05-25 — Issue #27: evaluate_strategy validates ks per-element at function entry
**Duration:** ~15 min · **Branch:** `session/2026-05-24-issue-27`

- `evaluate_strategy` at `chunking_lab/metrics.py:114` validated only that the `ks` *sequence* was non-empty implicitly via `max(ks) if ks else 5` — but non-positive elements flowed through `retrieved_docs[:k]` slicing at lines 170 and 172 without raising. `k=0` produced tautological `recall@0=0.0`; `k<0` silently miscounted via "all but the last N" slicing. **The wrong number, not an absent number** — same harm wording as the sister fix in `embedding-model-shootout` `run_sweep` (PR #28).
- Added an entry guard that raises `ValueError("ks must be non-empty")` for an empty sequence and `ValueError(f"every k in ks must be positive; got {sorted(bad_k)}")` for any non-positive elements, with all offenders collected in one pass so operators copy-paste the fix in canonical sorted form. Message shape matches the emb-shootout sister fix exactly so the two retrieval-comparator repos in the portfolio raise identically.
- Seven new tests in `tests/test_metrics.py` under a `#27` block: empty raises with `"ks must be non-empty"`; zero raises with `[0]`; negative raises with `[-1]`; mixed `(-3, 0, 5)` lists both bad values as `[-3, 0]` sorted ascending; parametrized positive acceptance over `(1,), (3, 5), (1, 3, 5, 10)` produces `recall_at_k` keys exactly equal to the input set. `_eval_with_ks(ks)` helper centralizes the fixture so each negative test only varies the field under test. Full suite 126/126 (was 119 after #25).

**Why this work, this session:** Direct mirror of `embedding-model-shootout` PR #28 shipped earlier this same day session. The two retrieval-comparator repos in the portfolio now defend their result-JSON shapes consistently against the silent-recall-corruption harm class. Fifth Phase B+C target after `llm-eval-harness` #40, `llm-cost-optimizer` #34, `rag-production-kit` #36, `embedding-model-shootout` #29.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the day-session loop. Build sequence #7 (`vector-search-at-scale`) is the natural next pickup if there's time before the 180-min cap.

## 2026-05-25 — Issue #29: strategy dataclasses + HashEmbedder isinstance(int) guards
**Duration:** ~25 min · **Branch:** `session/2026-05-24-issue-29`

- Five constructors validated `chunk_chars` / `overlap_chars` / `min/max_chunk_chars` / `dim` with sign-only checks. Non-int (float, NaN, fractional, bool) slipped through and failed deep in the chunking loop. The worst case: `overlap_chars = NaN` passed both sign-only checks and the `overlap >= chunk` comparison (NaN comparisons false), then `stride = chunk - NaN = NaN`, then `start += NaN`, then `while start < len(text)` is undefined for NaN — infinite-loop scenario in the worst case. Fractional `chunk_chars` silently truncated via slicing-int coercion, producing wrong-sized chunks. `HashEmbedder.dim` non-int reached the `% 8` check and raised with a misleading "must be a multiple of 8" message.
- Tightened `FixedSizeStrategy`, `LateChunkingStrategy`, `RecursiveStrategy`, `SemanticBoundaryStrategy.__post_init__` and `HashEmbedder.__init__` to require `isinstance(x, int)` (bool excluded explicitly since Python's bool subclasses int) before the existing sign comparisons. Existing message matchers ("chunk_chars", "overlap_chars", "dim") survive unchanged so no pre-existing test required updating.
- 35 new tests (7 parametrize tables × 5 bad values) in `tests/test_strategies.py` under a `#29` block: per-constructor per-field rejection over `[1.5, NaN, +Infinity, True, "5"]` + a boundary acceptance regression that proves the five-constructor valid-int construction still works. Test count 162.

**Why this work, this session:** Tenth Phase B+C target in the 360-min night session. Second PR in chunking-strategies-lab tonight; the first was via the Phase A fixup-merge of #28 (sign-only `ks` per-element validation in `evaluate_strategy`). The two together complete the constructor-input + comparator-input contract-tightening arc on the chunking surface.

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop across remaining unvisited-tonight-for-second-iteration repos: `vector-search-at-scale`, `python-async-llm-pipelines`. Each had a Phase A fixup-merge today but no Phase B+C finiteness sweep yet.

## 2026-05-26 — Issue #31: StructureAwareStrategy completes the #29 sweep
**Duration:** ~25 min · **Branch:** `session/2026-05-25-2200-issue-31`

- `StructureAwareStrategy` was the only strategy constructor #29 missed. Its `__post_init__` at `chunking_lab/strategies/structure.py:36-40` used a range-only check on `max_heading_level` and a sign-only `<= 0` on `max_chunk_chars`. Brought both fields into the portfolio's `isinstance(int) + reject bool` pattern; the existing range and positive errors remain reachable (tests pin this).
- Silent failure modes closed: `max_heading_level=True` silently bound to `1` (chunker degraded to splitting only on top-level `#`, semantic bug with no error); `max_heading_level=2.0` silently bound as float; `max_chunk_chars=True/NaN/Inf/4000.5` silently bound, then surfaced as misleading internal-site errors from the FixedSizeStrategy section-too-large fallback path (#29's tightened FixedSize caught them, but the error pointed at the wrong site).
- Six new parametrize blocks in `tests/test_strategies.py` following the existing `_BAD_INT` pattern: two type matrices (`max_heading_level`, `max_chunk_chars`), two acceptance matrices over the documented ranges, and two preservation pins ensuring the original "must be in [1, 6]" and "must be positive" errors remain reachable for plain out-of-range ints. 28 new collected cases; full suite 162 → 190. Ruff clean (`structure.py` ran through `ruff format` to normalize the new long isinstance lines).

**Why this work, this session:** Third Phase B+C target in the 360-min night session, continuing the portfolio-wide validation sweep started in Phase A's four PR merges. Picked via build-sequence #6 among repos with un-swept constructors after `prompt-regression-suite#38` (Phase B+C target #2).

**Open questions / blockers:** none — PR ready for review.

**Next session:** Continue the loop. `vector-search-at-scale` (build #7) had only one PR earlier today and may have un-swept constructors too; `python-async-llm-pipelines` (build #8) similarly.

## 2026-05-26 — Issue #33: Add `chunking_lab/io_utils.atomic_write_text`, route `run_matrix.py` through it
**Duration:** ~15 min · **Branch:** `session/2026-05-26-1944-issue-33`

Two production sites in `scripts/run_matrix.py` (per-strategy `RetrievalRun` JSON; markdown summary) used `Path.write_text`. The canonical-fixture write path was particularly load-bearing: a half-written `canonical__<strategy>.json` either fails the snapshot test loudly or gets committed and silently changes published numbers. New `chunking_lab/io_utils.py` matches the portfolio standard; both sites routed; 6 unit + 1 integration test added (suite 190 → 197). D-012 codifies the placement.

**Why this work, this session:** Fifth Phase B issue of today's DAY session. Portfolio atomic-write coverage now at 10 of 12 repos.

**Open questions / blockers:** none.

**Next session:** `vector-search-at-scale` (5 sites) is the last remaining repo. `nextjs-streaming-ai-patterns` has no on-disk write paths to harden, so completing vector-search-at-scale would saturate the portfolio at 12 of 12 atomic-write coverage.

## 2026-05-27 — Issue #35: CONTRIBUTING.md cadence-wording propagation
**Duration:** ~3 min · **PR:** #36

- Replaced pre-D-008 `~60-minute session cap` line with D-008 (180/360 min, multi-issue loop) and D-004 (Phase A PR auto-merge) wording, matching the bootstrap template post-portfolio-ops#3.

**Why this work, this session:** Iteration in the autonomous NIGHT session propagation arc for portfolio-ops#3.

**Open questions / blockers:** none.

**Next session:** continue portfolio propagation.

## 2026-06-01 — Issue #37: Queries-JSONL collecting-mode validator + cross-file corpus check
**Duration:** ~17 min · **Branch:** `session/2026-06-01-2320-issue-37`

- Shipped `chunking_lab.validate.validate_queries(path, corpus_dir=None)` — frozen `ValidationReport` with `n_rows`, `n_valid`, findings tuple. Sixteen finding codes covering `json.loads` failures (`malformed_json`, `not_an_object`), per-field schema gaps for all four required fields (`missing_<f>` / `non_string_<f>` / `empty_<f>`), uniqueness (`duplicate_id`), empty-file, and — when `corpus_dir` is provided — the cross-file `expected_doc_not_found` invariant.
- The cross-file check is the highest-leverage finding in this validator: a typo'd `expected_doc` silently invalidates recall (the run completes, the number becomes meaningless). Letting validate walk the corpus alongside the queries catches it.
- Wired `python -m chunking_lab.validate <path> [--corpus-dir DIR] [--json]` (no top-level console_script — D-004 minimalism kept; `scripts/` invocation style is the established shape). Exit codes 0 / 1 / 2 uniform with the sister validators.
- `tests/test_validate.py` is 33 cases — happy path against the shipped substrate (both standalone and with `corpus_dir`), accumulating-errors (no fail-fast), one parametrized positive per finding code (14 row-level codes), duplicate-`id`, blank-line skip, empty-file, FileNotFoundError on both missing path and missing corpus_dir, JSON-stable `to_dict`, frozen-dataclass lock, `REQUIRED_FIELDS` tuple lock, three `--corpus-dir` variants, and six CLI end-to-end cases.
- README "Architecture" tree gains the new module line; `docs/architecture.md` gains a `validate` pre-flight paragraph under §1 Pinned substrate and a `validate.py` reference in the "Where to look next" Substrate bullet. Architecture-doc lock passes structurally.
- Live-tested against the real 12-row `data/queries.jsonl`: exit 0 in one pass, both standalone and with `--corpus-dir data/corpus`. Confirms no false positives on the shipped substrate and that the cross-file invariant holds. Full suite 230 / 230 pass, ruff clean.

**Why this work, this session:** Second iteration of the day-session loop. Iteration 1 shipped the validate pattern in `embedding-model-shootout` (#45/#46). The chunking-lab `load_queries` fail-fast read is the same shape, and the 4-field schema with an `expected_doc` cross-file constraint made this the natural next target — and the first repo in the validate propagation arc where the cross-file invariant adds substantive value beyond JSONL shape lint.

**Open questions / blockers:** None — ready for review.

**Next session:** Continue the day-session loop. Candidate repos with fail-fast JSONL or data loaders: `vector-search-at-scale`, `python-async-llm-pipelines`, `agent-orchestration-platform`. Pick the next one not touched since 2026-05-27 and check for the same pattern.

## 2026-06-17 — Issue #39: Workflow YAML-parseability lock
**Duration:** ~10 min · **Branch:** `session/2026-06-17-1914-issue-39`

Added `tests/test_workflows_yaml_parseable.py` and pulled `pyyaml>=6.0`
into `[project.optional-dependencies].dev`. 3 tests today (1 smoke + 1
parse + 1 jobs for `ci.yml`).

**Why this work, this session:** Same rationale as the prior two hops
(`llm-eval-harness#60`, `rag-production-kit#52`) — propagating the
`portfolio-ops#30` lock that closed the 21-day silent CI outage in
`portfolio-ops#27`.

**Open questions / blockers:** none — full `pytest` (233 → 236) +
`ruff` clean locally; PR #40 open and waiting for CI.

**Next session:** continue propagation to the remaining 9 repos.

## 2026-06-18 — Issue #41: timeout-minutes guard + lock test
**Duration:** ~20 min · **Branch:** `session/2026-06-18-0318-issue-41`

- Added `timeout-minutes: 15` to every job in `ci.yml` (`lint`, `test`,
  `memory-check`). Uniform 15-min ceiling — no workload here approaches
  it and there's no current justification for tighter or looser bounds.
- Added `tests/test_workflows_timeout_minutes.py` — 10 new tests: 1
  smoke + 3 jobs × 3 parametrized invariants (`timeout-minutes` is
  present, is an int (not bool/str), is in policy band `[1, 30]`).

**Why this work, this session:** GitHub Actions defaults to 360 min/job
when `timeout-minutes` is unset, so a hung job (network stall during
`pip install`, infinite loop in a chunker test, stuck embedding-API
call) burns the full 6-hour ceiling. `llm-eval-harness` PR #63 shipped
the canonical first hop and the portfolio-ops audit (#36) added a
`--check missing-timeout` fingerprint that surfaces every unprotected
repo weekly. This PR is the third propagation hop after
`rag-production-kit` PR #55.

**Open questions / blockers:** none. Full pytest clean (+10 new tests),
ruff check + format both clean.

**Next session:** continue propagation across the remaining 8
unprotected repos. Next per D-009 + build-sequence:
nextjs-streaming-ai-patterns.

## 2026-06-18 — Issue #43: concurrency guard + lock test
**Duration:** ~10 min · **Branch:** `session/2026-06-18-1524-issue-43`

- Added top-level `concurrency: { group: ci-${{ github.ref }},
  cancel-in-progress: true }` to `ci.yml`.
- Copied `tests/test_workflows_concurrency.py` from llm-eval-harness;
  docstring origin updated to this repo's #43 via sed.

**Why this work, this session:** fourth per-repo hop in the
concurrency-lock propagation arc. Audit fingerprint shipped in
portfolio-ops #41 surfaces every workflow missing the lock.

**Open questions / blockers:** none. Test count 240 → 247.

**Next session:** continue propagation to remaining 8 repos.

## 2026-06-19 — Issue #45: validate CLI --out for sink-parity
**Duration:** ~22 min · **Branch:** `session/2026-06-19-0322-issue-45`

- Added `--out PATH` to `python -m chunking_lab.validate` so its
  output (human summary or `--json` payload) atomic-writes to disk
  instead of stdout. Sibling propagation of llm-eval-harness#66.
- `main()` routes through `chunking_lab/io_utils.atomic_write_text`
  when `--out` is set, else `sys.stdout.write(rendered)`. Findings
  print to stderr in human-readable mode regardless of `--out`.
- Exit-2 (file-not-found) raises before any rendering, so `--out`
  leaves no zero-byte sentinel.
- 6 new tests; README unchanged (no dedicated validate-CLI section
  exists in this repo's README).

**Why this work, this session:** propagation of the same recipe
landing in llm-eval-harness#66 minutes earlier. Canonical sink-parity
shape now propagated across two of the four repos that ship a
`validate` CLI.

**Open questions / blockers:** none. 247 → 253 pytest passes. PR #46
open and ready.

**Next session:** propagate to the remaining validate-CLI repos
(prompt-regression-suite, embedding-model-shootout) when scope allows.

## 2026-06-19 — Issue #47: RetrievalRun.from_json / QueryResult.from_json round-trip parity
**Duration:** ~30 min · **Branch:** `session/2026-06-19-issue-47`

- Filed issue #47 during this session's Phase A loop after spotting the asymmetry: `RetrievalRun` had `to_json()` but no symmetric reader; `tests/test_summary_snapshot.py` carried a 19-line hand-written reader helper that the snapshot tests used. Worked immediately.
- Added `QueryResult.from_json(payload)` and `RetrievalRun.from_json(payload)` classmethods. Both restore the frozen-tuple invariant on the read path; the `RetrievalRun` reader coerces `recall_at_k` / `snippet_hit_at_k` keys back from `str` to `int` (the write side stringifies them), defaults `wall_clock_ms` / `notes` to dataclass defaults for pre-D-009 JSON compatibility, and raises `KeyError` naming the missing field rather than silently filling defaults.
- Collapsed `tests/test_summary_snapshot.py:_load_run_from_json` from 19 lines onto `RetrievalRun.from_json`. The snapshot renderer doesn't read `per_query` so the previously hand-passed empty tuple was fine for the snapshot, but the rebuilt instance now carries the full `per_query` round-trip identity for the cross-check tests.
- 7 new round-trip tests in `tests/test_metrics.py`: identity for both classmethods, populated/empty `per_query`, str→int key coercion, missing-default-field acceptance, missing-required-field raise, and a cross-check against the committed `results/canonical__*.json` files (5 strategies, byte-for-byte round-trip through `to_json`).
- Ruff caught a UP037 quoted-self type annotation on the classmethod return types (incompatible with the file's `from __future__ import annotations`); dropped quotes, suite clean. Format check clean.

**Why this work, this session:** the portfolio is heavily saturated — most repos have zero open issues. The session's Phase A multi-issue loop demands substantive engineering, and this was a real API-completeness gap surfaced by reading the snapshot test helper. Pattern continues the dogfood→issue→PR loop from earlier sessions: spot the asymmetry in the test helper, file an issue, close it in the same session with the lock-test inverse-safety-net (round-trip + missing-required-key tests).

**Open questions / blockers:** none. 253 → 260 pytest passes. PR #48 merged.

**Next session:** the metrics module's serialization contract is now complete (`to_json` ↔ `from_json` round-trip, locked by 7 new tests). `QueryResult` and `RetrievalRun` remain `chunking_lab.metrics`-internal (not re-exported in `chunking_lab/__init__.py`); promoting them to the top-level API is a separate decision and not blocked. If similar asymmetries exist in sibling repos' \`*_run.to_json()\` surfaces (rag-production-kit `PhaseTimings`, llm-eval-harness `RunRecord`, etc.), the from_json propagation arc is a natural sibling pattern for future sessions.

## 2026-06-22 — Issue #50: semantic chunker preserves inter-sentence whitespace (offset↔text contract)
**Duration:** ~30 min · **Branch:** `session/2026-06-22-0430-issue-50`

- Found by reading `semantic.py`: `_split_sentences_with_offsets` drops the whitespace between sentences, and `_emit_block` built multi-sentence chunks by joining those stripped sentences while computing `end_offset` from the shortened length. So for any chunk spanning 2+ sentences, `source[start_offset:end_offset] != chunk.text` and `end_offset` undercounted the true span — unlike fixed/recursive, which uphold that contract. Demonstrated empirically (a 4-sentence single block reported `end_offset=92` for a 95-char span, truncating the last word).
- The existing `test_chunks_have_valid_offsets` *already* asserts the contract for semantic (its comment even claims semantic preserves source text), but its data + `threshold=0.4` only ever yields single-sentence semantic chunks under `HashEmbedder`, so the concatenation path was never exercised — false confidence.
- Fix: thread the source `text` into `_emit_block` / `_merge_too_small` and slice each chunk's text from the original (`text[start:end]`), preserving whitespace, across the small-block / max-split / min-merge paths. This also repairs the snippet-hit faithfulness metric, which couldn't match a snippet straddling a sentence boundary against whitespace-stripped text. 4 new tests; suite 260 → 264, no snapshot ripple. PR #51 ready.

**Why this work, this session:** the portfolio is saturated; this was a real correctness bug that the test suite *claimed* was covered, plus a faithfulness-metric undercount in exactly the multi-sentence-passage case the lab exists to measure — high value, not a synthetic fill.

**Open questions / blockers:** none.

**Next session:** a trailing semantic chunk shorter than `min_chunk_chars` with no successor to merge into still gets emitted (forward-only merge). Debatable-by-design; low-pri if a future session wants filler here.

## 2026-06-22 — Issue #52: semantic chunker — min-merge must respect the max_chunk_chars hard ceiling
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1116-issue-52`

- Found during Phase A (an Explore subagent flagged it after I'd cleared metrics/fixed/recursive/structure/late myself): `SemanticBoundaryStrategy` documents `max_chunk_chars` as a hard ceiling and `_emit_block` honors it, but the `min_chunk_chars` merge pass ran afterward and could merge a too-small chunk with its successor past the ceiling — and because merges chain greedily, the result grew well over it. Reproduced 127- and 106-char chunks against a 100-char cap.
- Fix: on conflict the hard ceiling wins (`min` is a soft floor). `_merge_too_small` now merges only when the combined source span stays within `max_chunk_chars`, else leaves the small chunk as-is. Span measured source-side, so the offset↔text contract (#50) still holds.
- 3 new tests (ceiling-never-breached + offset contract, merge-still-happens-when-it-fits via merged-vs-unmerged count). Suite 263 → 266, ruff clean. PR #53 ready.

**Why this work, this session:** the portfolio is saturated (only binary demo-capture tasks open). This was a real contract violation in the core chunker — the merge step silently undid the ceiling guarantee `_emit_block` works to maintain — and was untested. Higher value than a synthetic fill.

**Open questions / blockers:** none.

**Next session:** no specific lead — the semantic/structure/fixed/recursive/late strategies are all well-hardened. `metrics.evaluate_strategy`'s recall@k is effectively hit-rate@k (one relevant doc per query, which is fine); score-tie ordering in the chunk ranking is deterministic insertion order. If a future session needs work here, the from_json symmetry across `metrics.RetrievalRun` (already has from_json) vs. consumers is the remaining surface.

## 2026-06-22 — Issue #54: semantic — char-split a single sentence over the hard ceiling
**Duration:** ~25 min · **Branch:** `session/2026-06-22-1541-issue-semantic-ceiling`

- Found via a Phase A Explore-subagent sweep across all five strategies (the only real bug surfaced in an otherwise-saturated portfolio — python-async, vector-search, embedding-shootout, rag-kit, agent-orchestration and ai-app-integration all scanned clean this session). `SemanticBoundaryStrategy._emit_block` splits an over-cap block at *sentence* boundaries but never subdivides a single sentence longer than `max_chunk_chars`, so a run-on sentence was emitted whole — breaching the documented hard ceiling (line 61-62). This is distinct from #52, which was the `_merge_too_small` pass.
- Fix: extracted a `_append_capped` helper that char-splits an emitted span exceeding the cap into cap-sized pieces, mirroring `StructureAwareStrategy`'s section fallback. Runs that already fit emit as one chunk (unchanged). Offsets are sliced from `text`, so the #50/D-005 offset↔text contract holds on every piece.
- Added a test with a deliberately long single sentence asserting every chunk ≤ cap and the offset contract; tightened `test_semantic_max_split_preserves_offsets` to assert the ceiling. Verified the new test fails pre-fix. Suite 266 → 267, ruff clean. PR ready.

**Why this work, this session:** the only open issue was a `priority:low` demo-capture task; this was a real contract violation in the semantic chunker's core split path, found by dogfooding. Higher value than a synthetic fill.

**Open questions / blockers:** none.

**Next session:** the semantic/structure/fixed/recursive/late strategies are now well-hardened against the max-chunk-chars ceiling on both the merge (#52) and emit (#54) paths. No specific lead remains.

## 2026-06-23 — Issue #56: structure-aware preamble bypassed max_chunk_chars
**Duration:** ~25 min · **Branch:** `session/2026-06-23-0324-issue-56`

- Fixed a monster-chunk bug in `StructureAwareStrategy`. Content before the first markdown heading (a title block / abstract / intro) was emitted as a single chunk with no length check, while heading-bounded sections were correctly sliced to `max_chunk_chars`. A long lead-in therefore produced one oversized chunk — the exact thing the cap exists to prevent.
- Extracted a `_emit_capped` helper (one chunk if within the ceiling, else cap-sized pieces with `piece_idx`) and routed both the preamble and the sections through it. The section path's behavior is reproduced exactly, so existing structure tests stay green.
- Added `test_structure_caps_oversized_preamble` (every chunk ≤ cap, offset↔text contract #50 holds, preamble content reconstructed). Red pre-fix, green post-fix. Suite 267 → 268, ruff clean.

**Why this work, this session:** found by the night session's Phase A parallel dogfood sweep; a real correctness bug reachable through the public `chunk()` API on any markdown doc with prose before its first heading (which the committed corpus contains).

**Open questions / blockers:** none.

**Next session:** semantic chunker inter-sentence whitespace at forced split boundaries was deliberately left out of scope (separate strategy).

---
## 2026-06-23 — Issue #58: structure-aware no-headings fallback bypassed max_chunk_chars
**Duration:** ~20 min · **Branch:** `session/2026-06-23-0431-issue-58`

- Fixed a second monster-chunk path in `StructureAwareStrategy` (companion to #56). When a document has no ATX `#` headings, the fallback emitted the whole document as one chunk regardless of `max_chunk_chars`, so an unheaded doc (plain text, Setext `===`/`---` or RST headings the ATX regex doesn't match) produced a monster chunk.
- Routed the fallback through the same cap logic (one chunk if within the ceiling, else cap-sized pieces with `piece_idx`); short unheaded docs stay a single chunk. Added an oversized-fallback test + a short-doc guard. Red pre-fix, green post-fix. Suite 267 → 269, ruff clean.

**Why this work, this session:** found by a different-angle second pass in the night session's Phase A dogfood wave; a distinct code path from #56, reachable via the public `chunk()` API on any unheaded corpus document.

**Open questions / blockers:** none.

**Next session:** once #57 (the #56 preamble fix) merges, unify the no-headings fallback with its `_emit_capped` helper to remove the small inline duplication.

## 2026-06-23 — Issue #60: validate_queries skipped the duplicate-id check on field-error rows
**Duration:** ~25 min · **Branch:** `session/2026-06-23-1930-issue-60`

- A Phase A dogfood sweep of the validate path (steered away from the already-hardened semantic/structure strategies) found that `validate_queries` early-`continue`d on any field finding before the duplicate-id check. A row that was both a duplicate id and field-invalid reported only the field error, and the duplicated id was never recorded — so a later clean reuse also went unflagged. That broke the documented collecting-mode "every finding in one pass" contract.
- Fixed by running the dup check independently, guarded on a valid `id`, registering valid ids even on field-invalid rows, and counting `n_valid` only for fully-clean rows. Added both-on-one-row and cross-row-shadowing tests. Suite 270 → 272, ruff clean.

**Why this work, this session:** fourth dogfood find of the DAY session; the portfolio's only open `priority:high` issues were operator-blocked or `decision-revisit` security work, so fresh dogfood finds on priority-tier repos were the highest-value autonomous work.

**Open questions / blockers:** none.

**Next session:** none specific to this issue.

---
## 2026-06-24 — Issue #62: metrics from_json accepted corrupt recall@k / snippet-hit@k values
**Duration:** ~24 min · **Branch:** `session/2026-06-24-0340-issue-62`

- `RetrievalRun.from_json` promised a loud failure mode but only validated missing keys, not values. `recall_at_k` / `snippet_hit_at_k` are documented floats in [0, 1], yet a corrupt/hand-edited result file could load inf/NaN/negative/>1 silently — poisoning the strategy comparison (NaN sorts unpredictably; out-of-range recall can crown the wrong strategy) with no diagnostic.
- Added a `_validate_metric_map` helper rejecting non-numeric / non-finite / out-of-[0,1] values with a descriptive ValueError naming the field and k, wired into `from_json` for both maps. Same loader value-validation class as llm-eval-harness #83/#86.
- 12 new tests (parametrized corrupt values × both maps, non-numeric, inclusive 0.0/1.0 boundaries). Red via `git stash`, green after; committed canonical JSON round-trip still passes. Suite 272 → 284, ruff clean.

**Why this work, this session:** chunking-strategies-lab was the last unworked priority-tier repo this run (by build-sequence tie-break); the semantic/structure/validate paths were saturated, so a dogfood sweep of the metrics/loader path surfaced this.

**Open questions / blockers:** none.

**Next session:** embedder.py / corpus.py / the fixed & recursive strategies remain the dogfood frontier in this repo; `wall_clock_ms` value validation is a small deferred follow-up if wanted.

---
## 2026-06-24 — Issue #64: single-sentence semantic chunks breached the max_chunk_chars ceiling
**Duration:** ~22 min · **Branch:** `session/2026-06-24-1538-issue-64`

- `SemanticBoundaryStrategy.chunk` had a hand-rolled early return for the single-sentence case that emitted the whole sentence as one chunk without applying `max_chunk_chars`. The #54 fix hardened the cap on the multi-sentence `_emit_block` path, but that branch is never reached for a true single-sentence document (no terminal-punctuation boundary), so a long such doc was emitted as one oversized chunk.
- Routed the single-sentence case through the existing, tested `_emit_block(0, 1)`: within the cap it stays one `{distance_threshold}` chunk (unchanged); over the cap it char-splits into `size_capped` pieces, preserving the offset contract. Zero new code paths. 2 tests, red-without / green-with, full suite 286 pass, ruff clean.

**Why this work, this session:** found via a Phase A dogfood sweep (targeting the chunking strategies and metric aggregation); chunking-strategies-lab was next in build sequence among the priority tier (D-009) this run.

**Open questions / blockers:** none.

**Next session:** `metrics.py` cosine-tie ordering determinism is a minor runner-up (exact-tie-only, no dropped text).

---
## 2026-06-24 — Issue #66: cosine helpers missed non-finite components (silent corruption)
**Duration:** ~25 min · **Branch:** `session/2026-06-24-1920-issue-66`

- Both cosine helpers — `strategies/semantic.py:_cosine_distance` and `metrics.py:_cosine` — guarded the zero-norm degenerate input but not a non-finite (`NaN`/`±Inf`) embedding component. A poisoned BYO-`Embedder` vector made the result non-finite, which silently corrupted downstream behavior: a suppressed topic boundary (semantic: `dist >= threshold` is False for NaN → under-segmented chunk) and a NaN-poisoned `scored.sort()` ranking (metrics → wrong recall@k / snippet-hit@k).
- Added a result-finiteness check after the existing zero-norm guard in each helper, raising a clear `ValueError` (these helpers are the only line of defense, so a silent fallback would hide the poison). 13 tests including zero-norm-fallback regression guards. Full suite green, ruff clean.

**Why this work, this session:** the direct chunking-lab sibling of the embedding-seam finiteness guards shipped this same run in `llm-cost-optimizer` (#88, merged in Phase A) and `rag-production-kit` (#82); the #64 session close had already flagged `metrics.py` cosine as a frontier. chunking-strategies-lab is in the D-009 priority tier.

**Open questions / blockers:** none.

**Next session:** `metrics.py` cosine exact-tie ordering determinism remains a minor open runner-up (tie-only, no dropped text); a broader per-component seam validation at each `embedder.embed(...)` site is a possible narrow follow-up.

---
## 2026-06-25 — Issue #68: tied cosine scores ranked by insertion order (non-reproducible recall@k)
**Duration:** ~25 min · **Branch:** `session/2026-06-25-1536-issue-68`

- `evaluate_strategy` (in `chunking_lab/metrics.py`) ranked chunks with `scored.sort(key=score, reverse=True)`. On score ties — common with `HashEmbedder`, near-duplicate chunks, or genuine ties — Python's stable sort fell back to insertion order (the order `_materialize_vectors` emitted chunks, i.e. corpus iteration order), so the top-k set and `recall@k` / `snippet_hit@k` depended on incidental input ordering rather than the chunk set. For a strategy-comparison lab that's a reproducibility defect (this was flagged as a runner-up when #66 landed).
- Broke ties on the chunk's stable identity `(source_doc_id, start_offset, end_offset)` via `key=(-score, source_doc_id, start_offset, end_offset)` — negating the score rather than `reverse=True` so the tiebreak isn't reversed too (scores are finite by `_cosine` #66). Ranking is now a pure function of the `(score, chunk)` set. Two regression tests with a constant-vector embedder (order-independence; identity tiebreak), red-without / green-with. Suite 288 → 301, ruff clean.

**Why this work, this session:** chunking-strategies-lab is priority-tier (D-009) and was not touched earlier this run; this was its own already-acknowledged open follow-up, so a high-confidence real fix in a repo whose whole purpose is fair, reproducible measurement.

**Open questions / blockers:** none.

**Next session:** the determinism arc here now covers cosine finiteness (#66) and tie ordering (#68); no further tie-ordering gap known in the metrics path.

## 2026-06-26 — Issue #70: snippet-hit@k per-chunk docstring fix + fragmentation-gating lock test
**Duration:** ~25 min · **Branch:** session/2026-06-26-1511-issue-70

- Repo had zero open issues at session start; filed #70 from a code read during Phase A (chunking-strategies-lab is priority-tier and was stale past the 18h floor). Two defects around the headline `snippet-hit@k` metric.
- The `metrics.py` module docstring said the snippet must be "present in the concatenated text of the top-k retrieved chunks" — but the implementation is per-chunk (`expected_snippet in c.text` for each single chunk), and per-chunk is correct: concatenating the chunks would *heal* a passage fragmented across a boundary and invert the metric. The next clause of the same docstring already claimed the metric "gates strategies that fragment the relevant passage," so the docstring contradicted itself. Rewrote it to describe per-chunk semantics and call out why concatenated matching is deliberately avoided. No behavior change — the code was already right.
- The fragmentation case was asserted in the test-module docstring but never actually tested (the only snippet-miss test used a snippet absent everywhere). A refactor to concatenated matching would have passed every existing test while silently rewarding fragmenting strategies. Added a boundary-straddling regression test (`FixedSizeStrategy(chunk_chars=50, overlap_chars=0)`, a 17-char snippet pushed across offset 50 so it splits between two chunks; precondition asserts the snippet is in no single chunk but in their join, then `snippet_hit@k == 0`) plus an in-one-chunk positive companion. Suite 301 → 303, ruff clean.

**Why this work, this session:** chunking-strategies-lab is priority-tier (D-009) and stale past 18h; with no open issues, the highest-value move was hardening the trustworthiness of the lab's central metric — a real self-contradiction in its spec plus a missing lock on the exact behavior the lab exists to measure.

**Open questions / blockers:** none.

**Next session:** iteration 2 — add `Query.__post_init__` non-empty validation; an empty `expected_snippet` makes snippet-hit trivially 1.0 (empty string is a substring of every chunk) and bypasses `load_queries`' guard since `Query` is a directly-constructible public frozen dataclass.

## 2026-06-26 — Issue #72: Query field validation closes the empty-snippet snippet-hit bypass
**Duration:** ~20 min · **Branch:** session/2026-06-26-1516-issue-72

- `Query` is a public frozen dataclass constructed directly (metrics tests, the matrix script, any in-code query set), so `load_queries`' `_require_str` was not the only entry point and direct construction skipped all validation. The damaging case: an empty `expected_snippet` makes `expected_snippet in chunk.text` True for every chunk ("" is a substring of everything), so snippet-hit@k reads a trivial 1.0 for every strategy and silently corrupts the comparison; an empty `expected_doc` is the mirror (recall trivially 0).
- Added a `Query.__post_init__` backstop rejecting empty/non-string fields — the same fail-loud dataclass pattern as `FixedSizeStrategy.__post_init__` (#29) and the `_cosine` guard (#66). `load_queries` keeps `_require_str` for its file:lineno error context; `__post_init__` is the in-memory invariant for direct construction, so valid and malformed-JSONL behavior is unchanged. 10 new tests in `test_corpus.py` (parametrized empty/non-string per field + a valid constructor + an explicit empty-snippet regression). Suite 301 → 311, ruff clean.

**Why this work, this session:** filed as a deferred follow-up while working #70; both #70 and #72 harden the integrity of the lab's headline `snippet-hit@k` metric — #70 the semantics/lock, #72 the input validation.

**Open questions / blockers:** none.

**Next session:** snippet-hit@k integrity is now covered on both axes (metric semantics + input validation); no further known gap in that metric path.

## 2026-06-26 — Issue #74: Semantic greedy-packing path drops inter-sentence whitespace
**Duration:** ~25 min · **Branch:** `session/2026-06-26-2337-issue-74`

- `SemanticBoundaryStrategy._emit_block` has two paths. The whole-block path slices `text[block_start:block_end]` contiguously, preserving inter-sentence whitespace (the #50 contract). The greedy-packing path (block over `max_chunk_chars`) started each new run at the *next sentence's start*, so the whitespace in the gap between a flushed run and the next run was assigned to no chunk and silently dropped. Reproduced: a 3-sentence block at cap 50 produced chunks `(0,50)` and `(51,73)` — the space at index 50 was dropped, so `"".join(text[c.start:c.end])` no longer reconstructed the source.
- Fixed by beginning each new run where the previous one ended (`run_start = run_end`) instead of at the next sentence start, carrying the gap whitespace as the next run's leading text. Coverage now matches the whole-block path; cap accounting (span measured from `run_start` to the candidate sentence end) and the oversized-single-sentence char-split are unchanged. 2 regression tests; suite 313 → 315, ruff clean.
- Posted a precision correction on the issue: the original "companions. The" snippet example was misleading (it straddles the genuine split, unmatchable regardless). The accurate invariants are coverage/reconstruction and retrievability of a snippet that *includes* the previously-dropped whitespace (`" The sky is blue"`), which the tests assert.

**Why this work, this session:** fourth issue of a multi-issue DAY run. After rag-production-kit #90 I rotated to the next priority-tier repo in build sequence (chunking-strategies-lab), which had no open backlog, so I dogfooded it with an Explore agent and filed #74 from a reproduced finding.

**Open questions / blockers:** none.

**Next session:** `recursive.py` has a dead-equivalent duplicated brute-force block (`if not separators` and `sep == ""` branches are identical) — cosmetic redundancy, not a correctness bug; file separately if a session needs small cleanup work here.

## 2026-06-27 — Issue #76: run_matrix summary ignored a non-default --ks
**Duration:** ~20 min · **Branch:** `session/2026-06-27-0408-issue-76`

- `_render_summary` hardcoded `recall_at_k.get(1/3/5, 0)` (and snippet equivalents), but `--ks` lets the operator choose which k values are computed, and the per-strategy JSONs are keyed by those k. So a non-default `--ks` (e.g. `2,4,6`) made every `.get` miss and the summary table showed `0.000` for cells whose JSONs held real values (recall@2=0.5, @4=0.83, @6=0.92) — a silent cross-module value drop. The header even still said recall@1/3/5.
- Fixed by deriving the columns from `sorted(runs[0].recall_at_k)`; the per-column separators are unchanged, so the canonical `--ks 1,3,5` renders byte-identically (snapshot test untouched). Also fixed the per-strategy progress print, which hardcoded recall@5, to use `max(ks)` (= 5 on the default path, so unchanged there). Added a regression test. Suite 315 → 316, ruff clean.

**Why this work, this session:** tenth issue of a multi-issue NIGHT run; surfaced by a second-pass dogfood of priority-tier chunking-strategies-lab (the first pass was clean) focused on the less-trodden matrix renderer.

**Open questions / blockers:** none.

**Next session:** the matrix summary + progress output now honor `--ks`; the core chunking/metrics surface remains clean per two dogfood passes.

## 2026-06-27 — Issue #78: notebook charted stale fixtures over fresh runs
**Duration:** ~35 min · **Branch:** `session/2026-06-27-1521-issue-78`

- The comparison notebook's `_load_latest_per_strategy` selected the "newest" run per strategy with a plain lexicographic compare of the filename stamp prefix. Timestamped runs use a digit prefix (`YYYYMMDDThhmmss`) but the committed fixtures use the literal `canonical`, and `'c'` (0x63) sorts above every digit (0x30–0x39), so `"canonical" > "<any timestamp>"` is always `True`. Any fresh operator run sitting next to the committed `canonical__*` fixture was silently discarded and the notebook charted the stale HashEmbedder-era placeholder numbers — no error, no warning.
- Added a `_stamp_rank` key that ranks `canonical` lowest so any timestamped run supersedes it, applied in `_build_notebook.py`'s load cell and mirrored in `tests/test_notebook.py`. Regenerated and re-executed the notebook. Added a regression test for the mixed canonical+timestamp case (the existing helper test only ran against the canonical-only `results/`, so it never tripped the tie) and a lock test asserting the emitted cell carries the rank-based compare.

**Why this work, this session:** found via a 5-repo Phase A dogfood sweep of the priority tier; the other priority-tier repos returned honest "no solid bug" (heavily hardened), this was the highest-confidence reproducible find.

**Open questions / blockers:** none.

**Next session:** the notebook now always prefers a fresh run; nextjs-streaming-ai-patterns has a parallel dogfood find (error-recovery phase stuck on "recovering…") queued for this run.

## 2026-06-27 — Issue #80: chunk offsets are codepoint, not byte, offsets
**Duration:** ~20 min · **Branch:** `session/2026-06-27-2338-issue-80`

- `Chunk.start_offset`/`end_offset` were commented as "byte offset" but are populated by Python string slicing, so they're Unicode codepoint offsets. On multibyte text a consumer trusting the comment (`source.encode()[start:end]`) gets corrupted mid-character bytes. Found via a Phase A dogfood sweep and reproduced.
- Corrected the field comments + module docstring to codepoint semantics with the `source[start:end] == text` invariant, and added a parametrized multibyte test locking the contract across all strategies (the old offset test was ASCII-only).
- Suite 323 passed; ruff format/check clean.

**Why this work, this session:** Real correctness-of-contract issue in a priority-tier repo, with a valuable invariant-locking test; one of only two actionable findings across 8 deep dogfood sweeps.

**Open questions / blockers:** none.

**Next session:** Portfolio is saturated; remaining open issues are JT-decision (`decision-revisit`) or demo-video captures.

## 2026-06-28 — Issue #82: comparison notebook crashed on a non-default --ks
**Duration:** ~30 min · **Branch:** `session/2026-06-28-0332-issue-82`

- The comparison notebook builder hardcoded `ks=[1,3,5]` and indexed `recall_at_k["5"]`/`["1"]`/`["3"]`, so the headline visualization raised `KeyError` on any `results/` produced with a non-default `--ks` (a supported `run_matrix.py` flag). PR #76/#77 fixed this exact assumption in `run_matrix.py` but never propagated it to the notebook builder, which reads the same JSONs.
- Fixed by deriving `ks` from the loaded runs (load cell reports `recall@{max k}`, chart cells `sorted(int(k) for k in runs[0]["recall_at_k"])`, dynamic bar centering) — byte-identical render on the canonical `--ks 1,3,5` path. Re-synced `comparison.ipynb` cell sources preserving executed outputs; ruff-format clean. Added 2 regression tests for a `--ks 2,4` payload. Full suite green.
- Found via a Phase A dogfood sweep over 4 priority-tier repos (the other three — llm-eval-harness, rag-production-kit, nextjs-streaming-ai-patterns — came back clean/well-hardened).

**Why this work, this session:** only solid finding from the dogfood sweep; a real crash on the project's headline surface for a documented flag.

**Open questions / blockers:** none.

**Next session:** —

## 2026-06-28 — Issue #84: duplicate `ks` values double-counted recall/snippet-hit
**Duration:** ~25 min · **Branch:** `session/2026-06-28-1552-issue-84`

- `evaluate_strategy` validated `ks` for positivity but never deduplicated it. The hit-counter dicts (`{k: 0 for k in ks}`) collapse duplicate keys, but the per-query counting loop iterates the *raw* `ks`, so a duplicate `k` was incremented once per occurrence — pushing `recall_hits[k] / n` above 1.0. The runner then emitted a `RetrievalRun` whose `recall_at_k[1] == 2.0`, which its own `from_json` validator (`floats in [0, 1]`) rejects — i.e. a run it cannot reload. `snippet_hit_at_k` had the same defect.
- Reproduced firsthand with a single-doc corpus (top-1 always hits at k=1): `ks=(1, 1)` gave `recall_at_k = {1: 2.0}`. Fixed with a one-line order-preserving dedup (`ks = tuple(dict.fromkeys(ks))`) right after the positivity guard, so the counters, `max(ks)`, the loop, and the result dicts share one unique-key set. No behavior change for already-unique `ks`; the `set(keys) == set(ks)` contract from #27/#28 is preserved. Added a regression test proven to fail pre-fix; suite 325 → 326, ruff clean.

**Why this work, this session:** third substantive issue of a multi-issue DAY run (after the mcp-server-cookbook rebases and llm-eval-harness #114). Priority-tier chunking-strategies-lab had zero open issues, so this was filed from a Phase A dogfood sweep and fixed the same session — and unlike the two preceding clean dogfood passes (rag-production-kit, python-async-llm-pipelines), it surfaced a genuine, self-evident contract violation.

**Open questions / blockers:** none.

**Next session:** continue the loop if time remains.

## 2026-06-28 — Issue #86: structure strategy dropped a whitespace-only preamble (coverage gap)
**Duration:** ~20 min · **Branch:** `session/2026-06-28-1940-issue-86`

- `StructureAwareStrategy.chunk` only emitted the pre-first-heading span when it contained non-whitespace (the `.strip()` guard from #56). A document beginning with a blank line before its first `#` therefore had its leading whitespace dropped — the first chunk started at an offset > 0 and chunk spans no longer reconstructed the source. The tell was an internal inconsistency: the content-preamble path and the no-headings fallback both preserve full coverage (the fallback's invariant is locked by `test_structure_caps_oversized_unheaded_fallback`), and the `MD_DOC` fixture itself begins with `\n` so the path was already exercised — but existing tests only counted section chunks by `heading_level`, so the dropped newline went unnoticed.
- Fixed by folding a whitespace-only/empty preamble's leading whitespace into the first heading section (start it at offset 0) rather than emitting a useless whitespace chunk or dropping the bytes. Content-preamble behavior unchanged. Added 2 regression tests; suite 326 → 328 passed, ruff clean.

**Why this work, this session:** fourth substantive issue of a multi-issue DAY run, rotating to a fresh priority-tier repo each iteration (after #116, #104, #96) to avoid same-repo append-only MEMORY conflicts. chunking-strategies-lab had zero open issues; a Phase A dogfood sweep surfaced this single high-confidence finding (the other strategies/metrics verified robust).

**Open questions / blockers:** none.

**Next session:** continue the loop if time remains.

## 2026-06-29 — Issue #88: architecture.md undercounted finding codes (16 vs 17)
**Duration:** ~9 min · **Branch:** `session/2026-06-29-0401-arch-finding-code-count`

- `docs/architecture.md:84` said "Sixteen finding codes" but the validator (and the doc's own inline enumeration) sum to 17: 5 fixed + 3 per-field prefixes × 4 required fields. `test_validate.py` confirms (15 parametrized + 2 separate). Doc-only correction.

**Why this work, this session:** tenth issue of the night run, from the second parallel doc-contract subagent batch.

**Open questions / blockers:** none.

**Next session:** the finding-code count in architecture.md matches the validator.

## 2026-06-29 — Issue #90: semantic chunker dropped the inter-block separator at topic boundaries (coverage gap)
**Duration:** ~30 min · **Branch:** `session/2026-06-29-1931-issue-90`

- `SemanticBoundaryStrategy._emit_block` ended each block right after its last sentence's text (`block_end = sentences[end_idx-1][1] + len(...)`), while the next block started at the next sentence's offset. The whitespace separator *between* adjacent topic blocks — matched and skipped by `_SENTENCE_RE` in `_split_sentences_with_offsets` — was therefore emitted in no chunk. Those source characters fell into a coverage gap, so concatenating chunk text by offset no longer reconstructed the source. This is the between-block twin of the within-block gaps #50 (whole-block whitespace) and #74 (greedy-split within a block) closed; both prior fixes only covered paths inside a single block.
- The bug was latent because every existing semantic coverage test forces a *single* block (`distance_threshold=2.0`), and the per-chunk `text[start:end] == chunk.text` invariant held either way (each block slices its own text), so the offset tests passed. Reproduced firsthand: `"First sentence here.\n\nSecond sentence here."` at `distance_threshold=0.0` produced chunks `(0,20)` and `(22,43)` — indices 20,21 (`\n\n`) in no chunk.
- Fixed by tiling blocks contiguously: `block_end` now derives from the next block's start (`sentences[end_idx][1]`, or `len(text)` for the final block), carrying the inter-block separator as the preceding block's trailing text; the greedy path's final piece extends to `block_end` likewise. Since the next block's `block_start` is exactly `sentences[end_idx][1]`, consecutive blocks abut with no gap and no overlap. Post-fix, reconstruction + per-chunk slicing + contiguous tiling hold across empty, single-sentence, multi-block, unicode, and greedy+min-merge inputs. 2 lock tests on the previously-untested multi-block path, both confirmed failing on pre-fix code. Suite 328 → 330, ruff clean.
- A first-draft "boundary-straddling snippet is retrievable" test was dropped as a false premise: a snippet spanning a *real* topic split inherently lives in two chunks regardless of the fix — the genuine invariant is coverage/reconstruction, not single-chunk retrievability across a true split.

**Why this work, this session:** third substantive issue of a multi-issue DAY run (after `llm-eval-harness` #120 and `llm-cost-optimizer` #110). Rotated to priority-tier `chunking-strategies-lab` (build-sequence pos 6, zero open issues); a dogfood hunter targeting the offset/tiling invariant across strategies surfaced this between-block coverage gap.

**Open questions / blockers:** none.

**Process note:** the fix was written before the issue/plan were posted this time (a discipline slip); corrected by filing #90 and posting the plan, then moving the uncommitted work onto the session branch. Nothing was ever committed or pushed to `main`.

**Next session:** continue the loop on another repo if time remains.

## 2026-06-30 — Issue #92: whitespace-only required fields slipped #72's non-empty guard, silently corrupting metrics
**Duration:** ~20 min · **Branch:** `session/2026-06-30-1540-issue-92`

- #72 added a non-empty guard for the four required query fields but used `if not value`, which only rejects the literal empty string. A whitespace-only value like `"   "` is truthy and slipped through at all three enforcement points (`Query.__post_init__`, `load_queries._require_str`, `validate_queries._validate_row`), reintroducing the exact silent-metric corruption #72 closed: `expected_snippet="   "` makes `"   " in chunk.text` True for any chunk with three consecutive spaces, so snippet-hit@k reads a trivial 1.0; a blank `expected_doc` deflates recall to 0. Reproduced firsthand (all four fields accept `"   "`; the snippet case drove `snippet_hit_at_k == {1:1.0, 3:1.0, 5:1.0}`).
- Fixed `if not value` → `if not value.strip()` at all three points, kept in lockstep (whitespace-only now flagged under the same `empty_<field>` linter code; messages extended to "… non-empty or whitespace-only", which keeps the existing `… must be non-empty` test regexes matching). +23 tests including an inverse safety net (whitespace cases fail pre-fix), an over-rejection guard (internal whitespace like `"a b"` still accepted), and a regression mirror that a `"   "` snippet can't reach `evaluate_strategy`. Suite 330 → 353, ruff clean.

**Why this work, this session:** fourth issue of a DAY multi-issue run; `chunking-strategies-lab` had **zero open issues**, so dogfood-and-file. I reviewed metrics/validate/semantic/structure myself (all exhaustively guarded — and checking firsthand killed a bogus empty-snippet lead, since `Query.__post_init__` already rejects literal-empty) while an Explore hunter scanned the other seven modules; it surfaced this whitespace gap plus a BOM load-failure (filed as **#93**). Picked chunking-strategies-lab per the priority-tier build sequence after eval-harness/cost-optimizer/rag-production-kit, all shipped earlier this run.

**Open questions / blockers:** none — ready for review. #93 (BOM / `utf-8-sig`) left for a future session to avoid a same-repo MEMORY conflict with this PR.

**Next session:** continue the loop on another repo.

## 2026-06-30 — Issue #93: queries readers failed on a BOM-prefixed JSONL (utf-8 → utf-8-sig)
**Duration:** ~15 min · **Branch:** `session/2026-06-30-1940-issue-93`

- `load_queries` (`queries.py:84`) and `validate_queries` (`validate.py:131`) opened with `encoding="utf-8"`. A UTF-8 BOM (`EF BB BF` — Windows Notepad / some spreadsheet exports) survives `.strip()` (U+FEFF is not whitespace in Python), so it reaches `json.loads` on line 1: `load_queries` raised `ValueError: Unexpected UTF-8 BOM`, and `validate_queries` reported a spurious `malformed_json` finding. Fixed by opening both with `encoding="utf-8-sig"`, which strips a leading BOM transparently and is a no-op for BOM-less UTF-8.
- +2 tests: a BOM-prefixed file loads identically to its BOM-less twin via `load_queries` (asserting the on-disk bytes differ by the BOM), and `validate_queries` reports it clean with `n_rows == 2`. Both fail pre-fix (stash-and-rerun) with the exact `Unexpected UTF-8 BOM` error. (Edit slip: my first `old_string` for the shipped-clean test dropped its trailing `n_rows==12`/`n_valid==12` asserts, orphaning them into the new test — pytest surfaced `assert 2 == 12`; restored in a follow-up edit.) Suite 353 → 355, ruff clean.

**Why this work, this session:** fourth issue of a DAY multi-issue run (after nextjs #70, rag #108, llm-eval-harness #128). Picked as the last clean priority-tier issue once `llm-cost-optimizer` #97 fell through (decision-revisit, D-007). Filed **#95** for the parallel `load_corpus` BOM gap (`corpus.py:46`), which is silent rather than fatal — a BOM there becomes an invisible leading char in document text, shifting chunk offsets — deliberately out of this PR's scope.

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop. #95 (corpus BOM) awaits this PR merging first to avoid a same-repo MEMORY conflict.

## 2026-06-30 — Issue #95: corpus loader silently kept a BOM in document text (utf-8 → utf-8-sig)
**Duration:** ~15 min · **Branch:** `session/2026-06-30-2309-issue-95`

- `load_corpus` (`corpus.py:46`) read each `*.md` with `encoding="utf-8"`. A UTF-8 BOM (`EF BB BF` — Windows Notepad / some doc exporters) is not whitespace, so unlike the queries path it does **not** raise — it silently kept `U+FEFF` as an invisible leading character in the document text, shifting the first chunk's offsets by one and leaking `﻿` into snippet-match comparisons against a BOM-less twin. Fixed by reading with `encoding="utf-8-sig"`, which strips a leading BOM transparently and is a no-op for BOM-less UTF-8. This completes the BOM-tolerance arc started in #93/#96 — all three readers (`load_queries`, `validate_queries`, `load_corpus`) now use `utf-8-sig`.
- +1 test: `test_corpus_loader_handles_utf8_bom` writes a BOM-prefixed and a BOM-less copy of the same body into a tmp corpus dir, asserts the on-disk bytes differ by the BOM, then asserts the loaded text equals the body (no leading `﻿`) and that the two load identically. Fails pre-fix (stash-and-rerun) with the `﻿# Heading` leak; passes post-fix. Suite 355 → 356, ruff + format clean.

**Why this work, this session:** first issue of a DAY multi-issue run. `#95` was the followup filed during #93 for the third (silent) BOM reader; picked once `llm-cost-optimizer` #97 fell through as a decision-revisit needing JT (D-007).

**Open questions / blockers:** none — ready for review.

**Next session:** continue the loop on another repo.

## 2026-07-01 — Issue #98: validate_queries accepted expected_doc refs that never load (recall silently 0)
**Duration:** ~25 min · **Branch:** `session/2026-07-01-1939-issue-98`

- `validate_queries` checked each query's `expected_doc` against the corpus with a raw `(corpus_root / expected_doc).exists()`, but `load_corpus` only enumerates `*.md` files keyed by basename and `metrics` scores recall on that exact filename. So the validator green-lit an `expected_doc` that never becomes a loaded document: a non-`.md` file in the corpus dir (recall silently 0.0), a directory named `*.md` (which then crashes `load_corpus` with `IsADirectoryError`), or a case-mismatched name on macOS's case-insensitive FS. That is exactly the "typo'd doc reference that silently invalidates recall" the check's docstring promises to catch. Reproduced all three firsthand before filing.
- Fixed by checking membership against the real document set — `{p.name for p in corpus_root.glob("*.md") if p.is_file()}` — built once, mirroring `load_corpus`'s contract; the `is_file()` filter also pre-empts the directory crash. Docstring updated accordingly. +4 tests (three false-negatives flagged + a real-`.md` over-rejection guard); suite 356 → 360, ruff clean. Inverse safety net confirmed via `git stash`.

**Why this work, this session:** third issue of the DAY run. `chunking-strategies-lab` was selected by the D-009 priority-tier bias (no hard staleness rule fired). Its five chunking strategies came back clean under a 5000-doc fuzz sweep; the metrics/validate cluster surfaced this genuine validation gap.

**Open questions / blockers:** none — PR #99 ready for review.

**Next session:** `load_corpus` still crashes on a `*.md` directory even when no query references it — a separate, very-edge robustness gap left unfiled. Continue the loop.

## 2026-07-02 — Issue #100: escape pipes in the summary table (~15 min)

**What got done.** `scripts/run_matrix.py::_render_summary` builds the GFM summary table, interpolating each run's `strategy_name` into a cell. `strategy_name` is the one free-form cell (all others are formatted numbers), and it wasn't escaping `|` — so a pipe in it would split the cell into extra columns and corrupt the whole table when GitHub rendered it. Escaped `|` → `\|` before interpolation and added a lock test asserting the data row's unescaped-pipe count equals the header's (and the literal pipe survives). Reproduced firsthand first (`strategy_name="fixed|256"` gave 11 unescaped pipes vs the header's 10); verified the test fails pre-fix and passes post-fix. Full suite green (361 passed), ruff clean, and the committed `results/summary.md` snapshot is byte-unchanged since the five shipped strategies have pipe-free names.

**Why prioritized.** First issue of the day run. The priority-tier scan turned up only blockers or empty backlogs elsewhere (llm-cost #97 is a JT-decision one-way revisit, #18/nextjs #16 are operator-blocked demo captures, llm-eval-harness and rag-production-kit have zero open issues). #100 was the one actionable, unblocked, priority-tier issue — and it's the last latent instance of the confirmed recurring GFM-table pipe-escaping class already fixed in rag-kit #130, llm-eval-harness #134, and embedding-model-shootout #79.

**Open questions / blockers.** None. This closes the pipe-escaping class across all currently-cloned repos.

## 2026-07-03 — Issue #102: whitespace-only id emitted a spurious duplicate_id (~20 min)

**What got done.** `validate_queries` guarded its duplicate-id check with `id_value != ""` (`validate.py:193`), which only excludes the *literally*-empty string. A whitespace-only id like `"  "` is already reported as `empty_id` by `_validate_row` (`value.strip() == ""`, the #92 rule), yet the old guard let it register in `seen_ids` and emit a spurious `duplicate_id` on a repeat — flagging as "duplicate" a value already flagged as "empty", and registering the junk `seen_ids` entry the guard's own comment (lines 186–190) says it avoids. Changed the guard to `id_value.strip() != ""` so the duplicate check is in lockstep with the emptiness check. Added 2 regression tests (repeated whitespace-only id → exactly two `empty_id`, zero `duplicate_id`; and a whitespace id no longer shadows a later real id). Reproduced firsthand first, confirmed the test fails pre-fix and passes post-fix. Suite 361 → 363, ruff clean.

**Why prioritized.** First worked issue of the DAY run. Phase A merged 4 clean ready PRs (nextjs #73/#75, prompt-regression-suite #101/#102, both sibling pairs needing the documented serial memory rebase) and the audit came back clean (12 repos + the known operator-blocked portfolio-ops `trending-daily` stale-schedule). Selection rule 1 picked `chunking-strategies-lab` — the only priority-tier repo past the 18h floor (20h). It had zero open issues (portfolio saturated), so two parallel Explore hunters dogfooded it: the strategies/embedder hunter came back clean, the metrics/IO hunter surfaced this validate inconsistency. Reproduced firsthand before filing per the saturation guidance.

**Open questions / blockers.** None — ready for review. Deferred (out of scope): whether the linter/loader should treat ` abc ` and `abc` as the same id (id normalization) — separate concern, file low-priority if it proves real.

**Next in this session's loop:** rotate per selection — chunking-strategies-lab now worked; next priority-tier repo crossing the 18h floor is llm-cost-optimizer (16h, soon), else a non-tier repo by build sequence (python-async-llm-pipelines 52h and ai-app-integration-tests 44h are the stalest overall).

## 2026-07-03 — Issue #104: symbol-resolution doc-lock (propagates portfolio-ops #55) (~30 min)

**What got done.** `tests/test_architecture_doc.py` locked path tokens, active-decision coverage, and banned phrases — but never checked that the symbols `docs/architecture.md` *names* actually exist. That's the drift class portfolio-ops #55 catalogued portfolio-wide (a doc naming a nonexistent `BatchAPIBackend` / `compute_frontier` passes CI). Added `test_doc_symbol_refs_resolve` for the two citation styles this doc uses: `<submodule>.<symbol>` attribute refs and multi-word CamelCase public types (`HashEmbedder`, `LateChunkingStrategy`, `MiniLMEmbedder`, `RetrievalRun`), resolved against the `chunking_lab` package, its submodules, the `strategies` subpackage, and Python `builtins` (so the doc's `ValueError` / `KeyboardInterrupt` mentions stay valid without a hand-maintained allow-list). Single-word capitalized tokens and bare snake_case are excluded to avoid prose/field-name false positives. Baked in an inverse-safety-net test that injects a drifted symbol and asserts it's flagged, plus hard-pins for the skip-extension and subpackage sets. Suite 363 → 367, ruff clean.

**Why prioritized.** First worked issue of the DAY run. Phase A merged 4 clean ready PRs (chunking #103 whitespace-id fix, plus symbol-resolution locks in llm-eval #141, rag #119, llm-cost #123) and the audit came back clean (12 repos + the known operator-blocked portfolio-ops `trending-daily` stale-schedule). The actionable, non-blocked backlog is portfolio-ops #55 propagation; a portfolio-wide sweep showed chunking-strategies-lab (priority tier), vector-search-at-scale, python-async-llm-pipelines, and prompt-regression-suite still lack the lock. chunking is priority-tier, so it was the natural first pick.

**Open questions / blockers.** None — ready for review.

**Next in this session's loop:** continue #55 propagation to the remaining gap repos — vector-search-at-scale, python-async-llm-pipelines, prompt-regression-suite — one small PR each.

## 2026-07-04 — Issue #106: inverted Query validation error message
**Duration:** ~15 min · **Branch:** `session/2026-07-04-1526-issue-106` · **PR:** #107

- The `Query` field guard (`chunking_lab/queries.py:66,73`) raised `"{name} must be non-empty or whitespace-only"` when `not value.strip()` — i.e. exactly when the value IS empty or whitespace-only. The "or" phrasing reads as "whitespace-only is acceptable", the inverse of what the guard enforces. Reworded to `"must be non-empty and not whitespace-only"` in both `Query.__post_init__` and `_require_str`. The wording survived because three `tests/test_corpus.py` matchers hard-coded it (they were locking the bug); updated those three, while the two `must be non-empty`-prefix matchers stay valid because the new message preserves that prefix. Behavior unchanged (already correct per #72/#92); message-correctness only. Full pytest 367 passed, ruff check + format-check clean.

**Why this work, this session:** second issue of the DAY loop. Portfolio is deeply saturated — the pipe-escaping sweep (#89, in agent-orchestration-platform) closed the one substantive defect, and three parallel correctness bug-hunts of the priority-tier repos (llm-cost-optimizer, llm-eval-harness, rag-production-kit) all came up empty. A hunt of chunking-strategies-lab was clean on correctness but surfaced this one real user-facing message defect, verified by reading the guard directly.

**Open questions / blockers:** none — ready for review.

**Next in this session's loop:** the priority-tier repos are correctness-clean this run; further dogfood hunts hit diminishing returns (three empties). Wind down toward the session cap.

## 2026-07-05 — Issue #108: load_corpus crashes on a directory named *.md (validator/loader parity gap)
**Duration:** ~20 min · **Branch:** `session/2026-07-05-1530-issue-108` · **PR:** #109

- `load_corpus` (`corpus.py:45`) globbed `*.md` and immediately `read_text()`'d each match, but `glob("*.md")` also matches a *directory* whose name ends in `.md` (e.g. an exported `bundle.md/` folder) — so such an entry crashed the load with `IsADirectoryError`. The sibling validator (`validate.py:139`) already filters `if p.is_file()` and its `#98` comment asserts it mirrors `load_corpus` "files only" and even names this exact crash — but the loader was never brought into that parity. A corpus with a stray `*.md` directory therefore passed validation clean yet crashed on load. Reproduced firsthand on `main`.
- Fixed with `if not path.is_file(): continue` before the read; benchmark-neutral (shipped corpus has no such entry). Added a lock test verified to fail with `IsADirectoryError` pre-fix and pass post-fix. 367 → 368 passing, ruff clean. (Use `.venv`, not `test_venv` — the latter lacks pyyaml and errors 3 workflow-yaml tests on collection.)

**Why this work, this session:** second issue of the DAY loop. Portfolio is deeply saturated — Phase A found no mergeable PRs and a clean audit; eight dogfood hunts across two waves came up empty. Both shipped fixes (#107 in prompt-regression-suite, this one) came from leads a generic hunter *under-rated* as "design choices": here the hunter called it "a loud crash on exotic input, defensive rather than wrong-output," but the `#98` validator comment documents the crash as a known parity gap, making it a real intended-to-be-fixed bug.

**Open questions / blockers:** none — ready for review.

**Next in this session's loop:** correctness surface saturated (8 empty hunts); the remaining productive vein is re-examining hunter-dismissed "design choice" leads against objective invariants (invalid HTML, validator/loader parity). Continue only if another such lead survives firsthand reproduction.

## 2026-07-05 — Issue #110: load_queries raises AttributeError on well-formed non-object JSONL line
**Duration:** ~20 min · **Branch:** `session/2026-07-05-2311-issue-110` · **PR:** #111

- `load_queries` called `rec.get("id")` immediately after `json.loads` with no `isinstance(rec, dict)` guard, so a line that is well-formed JSON but not an object (a bare number, string, array, or bool) escaped as an uncaught `AttributeError` — breaking the loader's documented "raises `ValueError` on the first malformed line" contract. A caller catching `ValueError` around the loader would let the `AttributeError` slip through. Reproduced firsthand on all four non-object shapes before fixing.
- This was a loader/validator parity gap: the sibling validator `validate.py` already reports this exact shape as a `not_an_object` finding (with `got {type(obj).__name__}`) and has a test for it, while the loader had neither guard nor test. Fixed by adding `if not isinstance(rec, dict): raise ValueError(...)` mirroring the validator's message, plus a parametrized lock test. 371 → 372 passing, ruff clean.
- This is the direct sibling of #108, which fixed the same `isinstance`-style parity gap on `load_corpus` vs. `validate.py`. There are only two `json.loads` sites in the repo — the validator (already guarded) and this loader (was the last unguarded one), so loader/validator parity on malformed input is now complete.

**Why this work, this session:** portfolio is deeply saturated — Phase A merged two ready PRs (leh #143 GFM newline escaping, ops #59 memory) and found nothing else auto-mergeable, and the audit was clean. Of three collision/parity dogfood hunts (rag `fusion.py`, lco `pricing.py`/`router.py`, chunking `metrics.py`/`queries.py`), the first two came up empty (confirmed saturated), and only the loader/validator-parity lens on `queries.py` yielded a real, firsthand-reproduced bug.

**Open questions / blockers:** none — ready for review.

## 2026-07-06 — Issue #112: stale semantic canonical fixture + regen-drift guard (~35 min)

**What got done.** The tracked `semantic` canonical fixture had gone stale: the current chunker deterministically produces `n_chunks_total = 86` (with shifted recall@k / snippet-hit@k), but `results/canonical__semantic.json` and the `summary.md` semantic row still carried the 84-chunk numbers from the 2026-05-18 regen — so `run_matrix.py --canonical-out` no longer reproduced the committed fixtures. Verified firsthand that the drift is isolated to `semantic` (the other four match modulo the always-varying `wall_clock_ms`, and metrics are deterministic across runs). Regenerated just the semantic fixture and re-rendered `summary.md` from the committed JSONs for a minimal, single-row diff. Added `tests/test_canonical_fixture_freshness.py`, which re-runs every strategy with `HashEmbedder` and asserts the committed canonical metrics match a fresh run (excluding timing) — it fails on the pre-fix stale fixture and runs in ~0.2s. Full suite 378 passed, ruff clean.

**Why prioritized.** Second real bug of the NIGHT loop, surfaced by the wave-3 "run the documented example and verify against its claims" lens — the same lens that found mcp-server-cookbook #86 earlier this run. CI missed the drift because `test_summary_snapshot.py` only re-renders committed JSONs (internal consistency) and never runs the strategies.

**Open questions / blockers.** None — ready for review.

**Next session:** portfolio remains saturated; the "run-the-shipped-example-and-diff-against-committed-artifacts" lens is the productive vein in this state (2/2 real bugs this run). Other repos' examples were checked clean this run (ems 379 pass, leh CLI all offline commands verified).

## 2026-07-07 — Issue #114: from_json container-shape parity gap
**Duration:** ~25 min · **Branch:** `session/2026-07-07-1520-issue-114`

- `RetrievalRun.from_json` / `QueryResult.from_json` document a loud `KeyError`/`ValueError` contract (#62 closed the value axis), but a present-but-wrong-shape container escaped it: a metric map that is a JSON array/scalar hit `.items()` → `AttributeError`; a non-object `per_query` row or top-level payload hit `payload[...]` → `TypeError`. Reproduced firsthand on clean main.
- Added `isinstance(..., dict)` → `ValueError` guards at the top-level payload, both metric maps, and the `QueryResult` per-row payload — mirroring the sibling `load_queries` non-object guard (#110/#111). Parametrized regression tests across `[list, scalar, string, null]`; missing-key `KeyError` + corrupt-value `ValueError` confirmed unchanged.
- Reachable via `notebooks/_build_notebook.py` loading operator-regenerated `results/*.json`. Full suite 398 passed; ruff clean.

**Why this work, this session:** Same isinstance-after-`json.loads` container-parity vein as the `load_queries` fix (#110/#111) I shipped last week and the leh#150 fix landed earlier this same run; `from_json` was the last loader in the repo still missing the container guard. Found by a parallel dogfood hunt, verified firsthand.

**Open questions / blockers:** none.

**Next session:** metrics loaders now fully container-guarded; strategies/offset-contract/cosine all audited saturated.

---

## 2026-07-09 — Issue #116: summary.md embedder header diverges from persisted embedder_model
**Duration:** ~35 min · **Branch:** `session/2026-07-09-0315-issue-116` · **PR:** #117

- `scripts/run_matrix.py` rendered the `results/summary.md` embedder header from `type(embedder).__name__`, but every persisted `RetrievalRun.embedder_model` (and `test_summary_snapshot`'s re-render) uses `metrics._embedder_model_name(embedder)`, the canonical name source introduced with D-011. The two agree only for `HashEmbedder` (no `model_name` attr → class-name fallback), so CI (which only exercises the hash path) never caught it. For `MiniLMEmbedder` they diverge: header `MiniLMEmbedder` vs persisted `sentence-transformers/all-MiniLM-L6-v2`.
- Impact: the README documents the honest-numbers refresh of the *tracked* fixtures as `--canonical-out --embedder minilm`. Running that wrote a `summary.md` whose header disagreed with the committed `canonical__*.json`, permanently failing `test_committed_summary_md_matches_render_from_committed_results` on a correctly-regenerated honest fixture set — same "run the documented refresh and diff" failure class as #112.
- Fix: render the header from `_embedder_model_name(embedder)` (single canonical source). Byte-identical on the HashEmbedder canonical path (verified: `--canonical-out` regen changes only the non-deterministic `wall_clock_ms` column; header + metrics unchanged; disclaimer gate at line 89 still fires), self-consistent on the minilm path, empty-runs-safe (doesn't index `runs[0]`). Restored the timing-only regen churn per benchmark integrity.
- Added an end-to-end regression driving the real `main()` with a `model_name`-bearing stub embedder; fails pre-fix, passes after. Full suite 399 passed; ruff check + format clean.

**Why this work, this session:** Static priority-high queue globally exhausted; chunking-strategies-lab was the earliest stale priority-tier repo (>18h). Three parallel dogfood hunts (strategies / validate+loaders / run_matrix+rendering); two returned clean NONE, the run_matrix RUN-THE-DOCUMENTED-EXAMPLE lens surfaced this — the same lens that yielded #112 here. Verified firsthand before adopting.

**Open questions / blockers:** none.

**Next session:** chunking summary/render surface now single-sourced on `_embedder_model_name`; strategies, validate/loaders, offset-contract all re-swept saturated this run.

## 2026-07-09 — Issue #118: from_json raw TypeError on non-array list containers
**Duration:** ~20 min · **Branch:** `session/2026-07-09-1600-issue-118` · **PR:** #119

- #114 guarded the top-level payload, both metric maps, and each per-row shape in the metrics `from_json`, but left three list *containers* unguarded: a scalar/null `per_query` (RetrievalRun) or `retrieved_doc_ids_in_rank_order` / `snippet_hits_in_rank_order` (QueryResult) reached `for q in ...` / `tuple(...)` and raised a raw `TypeError`, escaping the documented `KeyError`/`ValueError` contract.
- Guarded all three as JSON arrays with a clean `ValueError`, mirroring #114's metric-map guard. 12 regression tests, all failing pre-fix. Full suite 411 pass, ruff clean. (The hunt agent flagged only `per_query`; I found and fixed the two additional QueryResult container siblings — not leaving my own fix incomplete.)

**Why this work, this session:** found via the sibling-branch-incomplete-fix meta-lens — the fifth hit of this run via that lens; reproduced firsthand before fixing.

**Open questions / blockers:** none — ready for review.

**Next session:** the isinstance-after-json.loads container-parity class is now fully swept in chunking (top-level + metric-map + per-row + list-containers) and leh (#156). Don't re-sweep.

## 2026-07-09 (PM) — Issue #120: from_json non-array `notes` — the last list container
**Duration:** ~20 min · **Branch:** `session/2026-07-09-1912-issue-120` · **PR:** #121

- #114 and #118 guarded the top-level payload, both metric maps, `per_query`, and the two rank-order lists — but neither touched `notes`, the one remaining list container built via `list(payload.get("notes", []))` on the `from_json` read path. A present-but-non-array `notes` (scalar/null) reached `list(...)` and raised a raw `TypeError`, escaping the documented loud `KeyError`/`ValueError` contract; a JSON string silently char-split (`"oops"` → `['o','o','p','s']`).
- Guarded `notes` as a JSON array with a clean `ValueError` before `list(...)`, mirroring the `per_query`/rank-order guards. 5 regression tests (scalar/float/null/bool + explicit string-char-splat lock), all failing pre-fix. Full suite 416 pass, ruff format/check clean.

**Why this work, this session:** found via the sibling-incomplete-fix meta-lens applied to my own prior #118 fix — reproduced firsthand before filing. This completes the chunking container-guard sweep: metric maps, per_query, rank-order, and now notes are all isinstance-guarded; no further list containers remain in `from_json`.

**Open questions / blockers:** none — ready for review.

**Next session:** chunking + leh container-guard class is now fully exhausted (leh dataset/calibration loaders re-verified fully hardened this run). Don't re-sweep this class in either repo.

## 2026-07-13 (Night) — Issue #122: architecture.md mermaid node labels named wrong dataclass fields
**Duration:** ~22 min · **Branch:** `session/2026-07-13-0510-issue-122` · **PR:** #123

- Two mermaid node labels in `docs/architecture.md` named fields that don't exist on the dataclasses they annotate. §1 labeled the `Query` node `Query (id, text, ...)`, but the dataclass field is `question` (the same doc's §1 prose and `data/queries.jsonl` both say `question`; a reader copying `query.text` from the diagram would hit `AttributeError`). §2 labeled `FixedSizeStrategy (chunk_chars, overlap)`, but the field is `overlap_chars` — the label pairs an exact param name with an inexact one.
- These labels are un-backticked and their tokens are bare snake_case, so the existing architecture-doc lock (which pins backtick slash-paths, dotted/CamelCase symbols, active-decision coverage, and banned phrases) never covered them and the drift stayed CI-green.
- Corrected both labels and added a code-tied lock: extract the parenthesized comma-separated field list next to a pinned set of type names (`Query`, `Document`, `FixedSizeStrategy`) and assert every token is a real `dataclasses.fields()` name of that type, with a whole-word match (`Query` ≠ `QueryResult`) and an inverse injected-drift guard. Verified the new lock flags exactly `text` on the pre-fix doc. Full suite 419 pass; the arch-doc lock file goes 14 → 17 tests; ruff format/check clean.

**Why this work, this session:** found via the "arch-doc drift beyond the lock lens" saturation-beater — hunt README/architecture claims the lock tests *don't* pin. The `Document`, `Chunk`, and `LateChunk` labels were audited and are accurate (the latter two are descriptive prose, not field lists), so only `Query` and `FixedSizeStrategy` needed fixing.

**Open questions / blockers:** none — ready for review.

**Next session:** the mermaid node-label field-name drift class is now locked in chunking. Check the sibling repos' architecture docs for the same class — a diagram node annotating a type with a field list that has drifted from the code.

## 2026-07-13 (night) — Issue #124: validate CLI non-UTF-8 file exits 2, not a traceback
**Duration:** ~15 min · **Branch:** `session/2026-07-13-1120-issue-124` · **PR:** #125

`python -m chunking_lab.validate` documents the exit-code contract "Exit 0 clean / 1 findings / 2 I/O error" (`validate.py:314`), and `main()` catches `FileNotFoundError`/`OSError` → exit 2. But `validate_queries` opens the queries file with `encoding="utf-8-sig"` and decodes lazily while iterating the file handle, outside the per-row `json.loads` try. A non-UTF-8 byte raises `UnicodeDecodeError` — a `ValueError` subclass, not an `OSError` — which escaped both catches and leaked a raw traceback at exit 1. Added an `except UnicodeDecodeError` clause → clean message + exit 2. This is the direct cross-repo sibling of the same fix in llm-eval-harness #174, prompt-regression-suite #126, and embedding-model-shootout #102; it also corrects a stale prior-session note that claimed chunking "has no CLI/contract" (it does — `validate.py` has an explicit documented exit-code contract). One CLI lock test; full suite (420) green, ruff clean.

**Why this work, this session:** Second hit of the night run, surfaced by a sibling-incomplete-fix hunt and verified firsthand.

**Open questions / blockers:** none — PR #125 ready for review.

**Next session:** Phase A merge PR for #124.

## 2026-07-14 (night) — Issue #126: validate --out output-write seam leaks a raw OSError
**Duration:** ~15 min · **Branch:** `session/2026-07-14-0538-issue-126` · **PR:** #127

`chunking_lab/validate.py` documents a "0 clean / 1 findings / 2 I/O error" exit-code contract, and #125 just hardened its input-read seam (non-UTF-8 → exit 2). But the output-write seam (`atomic_write_text(args.out, rendered)`) was unguarded: an unwritable `--out` (read-only filesystem, permission denied, or a path component that is a file → `NotADirectoryError`) made it raise `OSError`, escaping as a raw traceback at exit 1 — colliding with the "findings" code and breaking the I/O-error-is-exit-2 contract. Fixed by wrapping the write in `try/except OSError` → clean stderr + `return 2` (output-write sibling of #125; cross-repo sibling of llm-eval-harness #158/#159, vector-search-at-scale #97, python-async-llm-pipelines #84). Verified firsthand. One lock test; full suite (421) green, ruff clean. Scoped to validate.py only — `run_matrix.py`'s `--results-dir` write has no documented exit-code contract (only returns 0), so guarding it would establish a new contract, not fix a sibling.

**Why this work, this session:** Fifth hit of the night run — a firsthand cross-repo write-seam sweep continuation (pyasync #84 → vsas #97 → here), landing on the output-write sibling of my own #125 on the same file.

**Open questions / blockers:** none — PR #127 ready for review.

**Next session:** Phase A merge PR for #126.

## 2026-07-14 (night) — Issue #128: atomic_write_text overflows NAME_MAX on a long basename
**Duration:** ~12 min · **Branch:** `session/2026-07-14-0741-issue-128` · **PR:** #129

`atomic_write_text` built its temp file name as `.<basename>.<random>.tmp`, so a destination basename near `NAME_MAX` (255 bytes) overflowed the limit and raised `OSError` ENAMETOOLONG — even though a plain `write_text` of that same path succeeds. Reachable from `validate.py --out` and `run_matrix.py`'s per-strategy JSON writes. Identical to `rag-production-kit#128` and `mcp-server-cookbook#96`. Verified firsthand.

Fixed by porting the rag#128 fix (`_cap_base_for_temp`, 200-byte char-boundary budget). One regression test; full suite (422) green, ruff clean.

**Why this work, this session:** Seventh hit of the night run, part of a cross-repo `atomic_write_text` overflow sweep. The identical vulnerable helper was confirmed this run in **every** remaining Python repo; I fixed it in the priority-tier repos (leh #175, chunking #128, lco next) and **deferred the non-tier repos (ems, prs, pyasync, vsas) to the next run** — a real known cross-repo follow-up, prioritized not dropped per D-009. To resume: grep `prefix=f".{target.name}."` in `emb_shootout/io_utils.py`, `prompt_regression/io.py`, `async_pipelines/io_utils.py`, `vector_bench/io_utils.py` and port the same 200-byte cap; each has operator `--out` reachability.

**Open questions / blockers:** none — PR #129 ready for review.

**Next session:** Phase A merge PR for #128; continue the atomic-write sweep on the 4 non-tier repos.

## 2026-07-14 (night, issue #130) — strategy_name GFM cell escapes pipe but not newline (sibling of #100, ems#105)

`_render_summary` escaped `|` in the free-form `strategy_name` cell but not `\n`/`\r`. A GFM row is a single physical line, so a newline in the name split one result across two physical lines and broke every row after it, corrupting `results/summary.md`. Reachability is identical to the `|` case already guarded at the same site: the #100 comment documents `strategy_name` arriving from a BYO Strategy name or a `RetrievalRun` loaded from external JSON via `from_json`, and `from_json` (metrics.py:214) takes the raw value with no charset restriction.

Fix: collapse `[\r\n]+ → " "` after the pipe-escape (portfolio `md_table_cell` pattern, leh#134/ems#105). Verified firsthand: `from_json` with a newline strategy_name split the rendered row pre-fix; post-fix it's one line. Full suite 423 passed, ruff clean.

Found by a second-order hunt applying the corrected GFM-newline lens right after shipping ems#105: grep every sibling GFM emitter for an existing `|`-escape (the tell that the cell takes untrusted input), then check whether it also collapses newlines. chunking's `run_matrix` had the pipe-escape (#100) but no newline collapse. Shipped as PR #131. (vsas `cost_table` `source_cell` and aop `comment.ts` `escape()` also have pipe-escapes — aop is being hunted by a running agent; check vsas cost_table next.)

## 2026-07-15 — Issue #132: embedder_name header cell newline (sibling of #100/#130)

The just-merged #130 fix hardened the `strategy_name` GFM table-row cell in
`_render_summary` (pipe-escape + newline-collapse), but the same function has a
second free-form interpolation one line up — `embedder_name` in the `_embedder_:`
header — that got neither guard. `embedder_name` is `RetrievalRun.embedder_model`,
loaded verbatim via `from_json` (the same external-input reachability #130 cites),
so a newline splits the header across two physical lines and breaks the inline-code
span, corrupting the committed benchmarks doc.

Fixed by collapsing `[\r\n]+` → space before interpolation. Notably, the
pipe-escape half of the portfolio `md_table_cell` pattern is deliberately omitted
here: this cell renders inside an inline-code span (not a GFM table cell), where
backslash-escapes are literal, so `\|` would render a visible backslash. Only the
newline collapse — the class that actually corrupts a header line — is applied.
Verified firsthand; full suite green.

Why prioritized: sibling-incomplete-fix meta-lens on this run's Phase-A-merged #130,
surfaced by a parallel hunt agent and verified firsthand.

## 2026-07-16 (night) — backtick splits embedder_name header code span (#134)

`_render_summary` wraps the free-form `embedder_name` in an inline-code span (`` `{embedder_name}` ``). PR #133 collapsed newlines in this cell, but the code-span delimiter — the backtick — was never neutralized. A backtick in the model name (same external `from_json` reachability the #133 fix accepts) prematurely closes the span, splitting `` `a`b`c` `` into two code spans and leaking the middle out as prose into the tracked `docs/benchmarks.md`.

Fixed by `.replace("`", "'")` after the newline collapse so the identifier stays one span. #133's decision to skip *pipe*-escaping here stays correct (the pipe is inert inside a code span) — the backtick is the delimiter that actually breaks it. Verified firsthand. Added a lock test asserting exactly two backticks survive. PR #135. Lens: a code-span cell needs backtick neutralization, not the pipe-escape/newline-collapse a table cell needs.

## 2026-07-20 (night) — issue #136: distance_threshold missing its type/bool guard

`SemanticBoundaryStrategy.distance_threshold` (a public tunable float) was guarded
only by a `0 <= x <= 2` range check, while its sibling int fields
(`min/max_chunk_chars`, #29) reject bool and non-int. So a boolean threshold
silently acted as `1.0`, and a non-numeric raised a raw `TypeError` instead of a
clean `ValueError`. Added the `isinstance(bool)`/`isinstance((int,float))` guard
before the range check, matching the siblings and the portfolio float-field
pattern. Found by a second-order sibling hunt on the ems#108/#109 bool vein — the
"a bool guard on one field/path doesn't cover the same dataclass's other numeric
fields" lens. Four tests; NaN/inf rejection preserved. PR #137.

## 2026-07-21 — LateChunkingStrategy.document_weight bool/type guard (#138, PR #139)

`document_weight` was the one float field of `LateChunkingStrategy` and was
validated range-check-only, skipping the bool/type guard its sibling int fields
(`chunk_chars`, `overlap_chars`, #29) already carry. This is the exact sibling of
the `SemanticBoundaryStrategy.distance_threshold` gap fixed in #137, one strategy
class over. Verified firsthand: `document_weight=True` was accepted and silently
acted as 1.0 (pure-document embedding, every chunk identical), and a non-numeric
string raised a raw `TypeError` at the `<=` comparison instead of a clean
`ValueError`. Added the `isinstance(bool)`/`isinstance((int, float))` guard before
the range check, mirroring #137; three tests. Found via the sibling-incomplete-fix
lens on this run's just-merged #137.

## 2026-07-31 — ruff 0.16.1 started formatting Markdown (#142, PR)

CI installs ruff unpinned through `pip install -e '.[dev]'`, and ruff 0.16.1 —
released since the last green run — extended `ruff format` to Python code
blocks *inside Markdown*. Nothing in this repo changed; the tool's scope did.
Six portfolio repos broke the same way on the same day: rag-production-kit,
llm-eval-harness, chunking-strategies-lab and llm-cost-optimizer went red on the
morning's merges, while prompt-regression-suite and python-async-llm-pipelines
were latent, set to go red on their next push.

The trap is version skew. Local venvs still carry 0.15.13, so `ruff format
--check` passes locally and fails in CI; reproducing it at all meant installing
0.16.1 into a throwaway venv. I only found it because my own in-flight PR went
red on lint and `main` turned out to be red too.

Reformatting the Markdown would have been the wrong fix. The lint contract here
has always been "format Python source", and prose is not Python source. The
sharpest case is chunking-strategies-lab, where the same sweep wanted to rewrite
`data/corpus/05_async_pipelines.md` — a pinned benchmark corpus document.
Editing a code block inside it changes the text the chunkers run over and shifts
every canonical metric. A lint tool must never rewrite a benchmark input.

So: `extend-exclude = ["*.md"]`, which re-states the scope the config always
meant, plus a lock test so a future pyproject cleanup can't silently re-expand
it. The test asserts on the config rather than shelling out to ruff, because the
intent needs to be un-droppable and the assertion has to hold on any ruff
version — including ones predating the Markdown feature, which is the very skew
that let this land unnoticed. Amusingly, the lock test itself tripped a *second*
0.16.1 change: UP036 now flags the `sys.version_info >= (3, 11)` tomllib import
guard at `target-version = "py311"`. Lint rules drift on minor releases too, not
just formatter scope.

Pinning a ruff range in `.[dev]` is the deeper fix, but that is a dependency
policy call across six repos rather than a bug fix, so it is flagged for JT
rather than made unilaterally.

## 2026-07-31 — `_SENTENCE_RE` missed non-ASCII terminators and closing punct (#140, PR #141)

`_SENTENCE_RE` — the splitter the entire `SemanticBoundaryStrategy` rests on —
was the bare `(?<=[.!?])\s+`. That is the cross-repo sibling of
rag-production-kit's two sentence-split sites, both of which had already been
hardened twice (rag#144/#161 on the generator, rag#146/#162 on the rewriter).
Ours had neither fix.

The CJK harm is the serious one. With no recognized terminator a Chinese or
Arabic document parses as a *single* sentence, and `chunk()` has an explicit
`len(sentences) == 1` branch that routes straight to `_emit_block` and
char-splits at `max_chunk_chars`. The semantic-boundary strategy silently
degrades to a naive fixed-size split, with no diagnostic at all. Separately, a
closing quote or bracket between the terminator and the whitespace
(`'rose." Then'`) hid the boundary, so two sentences embedded as one unit and
the distance peak that *was* the topic boundary never got computed.

The lesson worth keeping: **porting rag's regex verbatim does not fix the CJK
case.** rag's pattern still requires `\s+`, and CJK prose puts no whitespace
between sentences — so the unspaced document stays one sentence even once `。`
is a recognized terminator. I only caught that by running the ported regex
against the harm I'd claimed, rather than by reading it. The fix needed a second
branch: a zero-width boundary after a full-width terminator, which is safe
precisely because `。！？` are unambiguous sentence enders, unlike ASCII `.` with
its decimals and abbreviations. That branch then had a bug of its own — without
a negative lookahead for closers, both its alternatives fire around `了。」然後`
and orphan the bracket as a one-character sentence. Also caught in testing.

`tests/test_canonical_fixture_freshness.py` correctly flagged the behavior
change. Fixtures were regenerated through the documented
`run_matrix.py --canonical-out` path: semantic recall@1 went 0.167 → 0.250 and
recall@5 0.667 → 0.750 on the pinned corpus — real measured numbers off the
deterministic `HashEmbedder`. The four non-semantic fixtures were reverted since
their only delta was wall-clock noise, and `summary.md` was re-rendered from the
committed JSONs, keeping the artifact diff to the one row that actually moved.

## 2026-08-03 — Issue #145: a guard that covered one member of a two-member extra

`test_chart_cells_handle_non_default_ks` is the only test in
`tests/test_notebook.py` that needs matplotlib as well as nbformat, and it
imported matplotlib bare. The module-level guard is
`pytest.importorskip("nbformat")`, so in an environment with nbformat but not
matplotlib the guard passes and that one test raises `ModuleNotFoundError`
instead of skipping.

That matters because D-009's own rationale is what makes `[notebook]` safe as
an opt-in extra: "test uses importorskip so base ci passes". That is a promise
about every absent member of the extra, not just the one the module guard
happens to name. And a partial install is ordinary rather than exotic —
nbformat arrives on its own with plenty of Jupyter-adjacent tooling, so a
contributor who happens to have it gets a hard error from a suite documented to
skip.

Worth being clear that this *upholds* D-009 rather than revisiting it. The
separate question — whether CI should run these tests at all — is a genuine
D-009 revisit and went to JT as #144. This fix is independent of how that
lands.

Verified all three install states in fresh 3.11 venvs: neither module present
(the whole module skips), nbformat only (was a hard error, now 10 pass and 1
skips), both present (all pass). Full suite 458 passed, ruff clean on 0.15.13
and 0.16.1.

The lock generalises past matplotlib: it reads the `[notebook]` distribution
list out of `pyproject.toml` and scans this file's source for imports of those
distributions with no matching `importorskip`, so an unguarded `import jupyter`
would fail the same way. It scans source rather than importing anything, so it
holds in exactly the minimal environment it protects, and I confirmed it fails
with the right diagnostic by restoring the bare import.

The generalisable lens: when a module-level `importorskip` guards one member of
a *multi-package* extra, any test needing a different member needs its own
guard. `[plot]` in ems and vsas are single-package and immune; `[sbert]` here
(sentence-transformers + numpy) is worth a look. Shipped as PR #146.

## 2026-08-05 — `from_json` validated the metric maps and nothing else numeric (#147)

`RetrievalRun.from_json` is the documented read path for a result file that
didn't come from this process — an external generator, a hand-edit, a file
copied between machines. Its docstring made a promise:

> Raises `KeyError` with the missing field name when a required key is absent,
> and `ValueError` when a metric value is non-numeric, non-finite, or outside
> `[0, 1]` — the failure mode is loud, not silent, on both the key and the
> value axis.

`_validate_metric_map` kept that promise for `recall_at_k` and
`snippet_hit_at_k`. The three other numeric fields on the same read path —
`wall_clock_ms`, `n_queries`, `n_chunks_total` — went straight into the frozen
dataclass with nothing checked.

That would be inert if those fields were inert. They aren't: every one of them
renders into `results/summary.md`, the tracked canonical aggregate the README
links. So the loader that loudly refuses `recall@1 = 1.5` was quietly
publishing `wall-clock (ms) = nan`. For a lab whose whole output is
measurements, that is the worse of the two failures.

The reachability is not exotic. `json.loads` accepts the bare `NaN` and
`Infinity` literals by default, so a non-finite latency needs no Python in the
loop at all — a text editor and a result file are enough. Patching exactly one
field of the committed `results/canonical__fixed-size.json` and re-rendering
through `scripts/run_matrix.py::_render_summary` reproduced all six shapes
before any code was written:

| patch | result |
| --- | --- |
| `"wall_clock_ms": NaN` | published `nan` |
| `"wall_clock_ms": Infinity` | published `inf` |
| `"wall_clock_ms": true` | published a **fabricated** `1` ms |
| `"wall_clock_ms": -5.0` | published negative elapsed time |
| `"wall_clock_ms": "19.9"` | raw `ValueError: Unknown format code 'f'` from the renderer |
| `"n_chunks_total": "many"` | published `many` in the `n_chunks` column |
| `"n_queries": true` | published `_n_queries_: True` in the header |

The `true` case is the recurring portfolio trap in a new spot: `bool`
subclasses `int`, so an `isinstance(v, (int, float))` check alone admits it,
and it renders as a plausible one-millisecond measurement rather than as an
obvious error.

The fix adds `_validate_wall_clock` (non-bool number, finite, `>= 0`) and
`_validate_count` (non-bool int, `>= 0`), both reusing the field-named
`ValueError` shape `_validate_metric_map` already established, and updates the
docstring to enumerate the contract per field instead of gesturing at "a metric
value". D-009 is preserved rather than revisited: `wall_clock_ms` still reads
through `.get(..., 0.0)`, so a pre-D-009 file with no such key loads clean and
only a *present-but-corrupt* value raises. All five committed canonical
fixtures still round-trip byte-identically, which has its own test.

The tests are deliberately anchored to the corruption rather than to the
exception type. Four of them construct the dataclass directly, bypassing the
loader entirely, and assert what `_render_summary` actually emits — `nan`,
`inf`, `1`, `many`, `_n_queries_: True`. If someone later widens a catch or
drops a check, those assertions still say precisely what comes back, so the
guard tests can't decay into assertions about nothing.

Two lenses worth carrying forward. First: a validator *named after a subset*
makes its own gap read as intentional scope. `_validate_metric_map` names the
two fields it covers, so nothing about the call site looks unfinished — when a
docstring promises that "a numeric value" is validated but the helper is named
for one family of numeric values, enumerate the read path's other numeric
fields one by one. Second: the container axis and the value axis are separate
sweeps. #114, #118 and the `notes` guard closed the container axis across this
entire function — top level, both metric maps, `per_query`, the rank-order
lists, `notes` — and each one looked like it finished the job while three
scalars sat unchecked on the other axis.

Declined as churn: type guards on the three free-form string fields, since the
renderer already neutralizes pipes, newlines and backticks in those cells
(#100/#130/#133/#135). Noted but not filed: `run_matrix.py --ks abc` leaks a
raw traceback, but `run_matrix` has no documented exit-code contract the way
`validate.py` does, so guarding it would establish a contract rather than fix a
sibling — the same reasoning #126 used to scope itself.

Full suite 504 passed; ruff clean under both the pinned-local 0.15.13 and the
0.16.1 CI installs.

## Session 2026-08-06 — the flagship script never got the exit-code contract (#149)

`docs/architecture.md` states it plainly:

> exit codes 0 / 1 / 2 are uniform with `eval-harness validate`,
> `prompt-snap validate`, and `emb-shootout corpus validate` in the
> sister repos so consumers can chain validators.

Issues #124–#127 delivered that on `chunking_lab/validate.py`.
`scripts/run_matrix.py` — the script the README leads with, the one that
writes five JSONs and a summary — never received it. Every operator
mistake left as a raw traceback at exit 1:

```
--ks ''                    ValueError: ks must be non-empty                        exit=1
--ks abc                   ValueError: invalid literal for int() ... 'abc'         exit=1
--ks 1,-3                  ValueError: every k in ks must be positive; got [-3]    exit=1
--embedder minilm          ImportError: MiniLMEmbedder requires the 'sbert' extra  exit=1
--results-dir afile/sub    NotADirectoryError: [Errno 20] Not a directory          exit=1
```

### Its one clean-failure arm was unreachable

```python
try:
    from chunking_lab.embedder import MiniLMEmbedder
except ImportError as e:  # pragma: no cover - lazy import path
    raise SystemExit("::error::--embedder minilm requires the `[sbert]` extra: ...") from e
return MiniLMEmbedder(model_name=CANONICAL_EMBEDDING_MODEL)
```

`MiniLMEmbedder` imports fine without `sbert` — it lazy-imports
`sentence_transformers` inside its own `__init__`, deliberately, so
"the package still imports cleanly without the extra." So the import
here can never raise. The real `ImportError` arrives one line later,
from the *constructor*, outside the `try`. The friendly message the
author wrote never reached a single operator.

The `# pragma: no cover` was the tell. Nothing exercised that arm
because nothing could.

There was a second defect stacked on the first: `raise SystemExit(<str>)`
prints the string and exits **1**, not 2 — so even a firing guard would
have returned the wrong code, while carrying the `::error::` marker this
repo pairs with exit 2 everywhere else.

### Deriving the `--ks` rules instead of restating them

Three of the four bad `--ks` values already had a correct, well-worded
guard in `metrics.evaluate_strategy`. The library was doing its job; the
CLI seam simply never translated it.

The tempting fix is to write the checks again in the CLI. That would
create a second copy of the rule to keep in sync — the exact shape this
PR is fixing elsewhere. So `validate_ks` came out of
`evaluate_strategy`'s body into a module-level function that both call.
A test asserts `run_matrix.validate_ks is metrics.validate_ks` *and*
that the rule's text doesn't appear in `main`'s source at all.

`--ks` is pure string parsing, so it's now pre-flighted before the
embedder build and the corpus load — the operator isn't made to wait to
be told the flag is wrong. A test monkeypatches `load_corpus` to explode
and asserts it's never reached.

### One existing test changed

`test_run_matrix_routes_through_atomic_helper` asserted the write-seam
`OSError` *propagates*. Its subject — the write routes through
`atomic_write_text`, evidenced by no partial artifacts — is unchanged
and still asserted; it now expects `rc == 2`. That's the same transition
`validate.py --out` made in #126, and its docstring now carries the same
wording the llm-cost-optimizer sibling uses for it.

### Test discipline

Every new test pins the **message**, not just the code. Exit 2 has
several causes in this script, so a code-only assertion would pass for
the wrong reason — the trap embedding-model-shootout#112 hit. There's
also a sweep test asserting that no bad-flag combination returns exit 1,
which is reserved (it collides with the "findings" code in the sibling
validators), so a future flag can't reopen the gap.

517 green, ruff clean, canonical fixtures untouched. Anti-vacuous check:
reverting only the three behavioural arms, leaving `_fail` and
`validate_ks` defined so collection still works, fails 11 of the 13 new
tests. The two that stay green are the happy path and the
`MiniLMEmbedder`-is-importable lock, which are true either way by design.

### Two things worth carrying forward

When a repo hardens an exit-code contract, ask **which entry points got
it**. The #124–#127 wave touched `validate.py` only; the flagship script
was never swept. Grep for every `argparse` `main` and probe each one,
not just the one the original issue named.

And: capture an exit code *before* piping. An earlier probe of mine ran
`python ... | tail -2` then read `$?`, got `tail`'s status, and briefly
looked like it had found a second bug in `validate.py --out`. It hadn't —
that path exits 2 correctly.

## 2026-08-12 — a code comment served to retrieval as a section title (#152)

`StructureAwareStrategy` splits markdown on `_HEADING_RE`, a line-anchored
`re.MULTILINE` pattern. It has no idea code fences exist, so a `#` comment
inside a ` ```python ` block was an ATX heading as far as it was concerned.

The wrong split is the least interesting part. The module docstring says the
heading text goes into metadata "so retrieval can use it as a title field" —
which means `# Set the pool size to match your worker count` was handed to
retrieval as a document section title, at `heading_level=1`, indistinguishable
from a real one. And `###` is a perfectly ordinary Python comment, so the bug
also fabricated level-3 sections; it was never about single-`#` lines. The
fence itself came out torn in half, opener in one chunk and closer in another.

The general shape: **a line-anchored `re.MULTILINE` pattern over markdown is
blind to block context.** Same family as the `_SENTENCE_RE` lookbehind (#140)
and the backtick-in-code-span vein. The question that finds them is "what
block structure does this regex not know about?"

This one is latent on the pinned corpus — two of the five documents have
fenced blocks, but none has a heading-shaped line inside one. That made
fixture identity the actual test of the fix rather than an afterthought. I
regenerated all five canonical results into a tmpdir and diffed every field
except `wall_clock_ms`: zero non-timing differences, `n_chunks` still 28,
every recall and snippet-hit figure unchanged across all five strategies. A
diff there would have meant the fix reached somewhere it shouldn't.

Two process notes. Running `run_matrix.py --canonical-out` in place dirties all
six committed artifacts with wall-clock noise alone — use `--results-dir` on a
tmpdir. And the anti-vacuous check had to be narrowed: reverting `structure.py`
wholesale broke test *collection*, because the test module imports
`_fenced_spans`. That's a green-looking outcome where no assertion ran at all.
Reverting only the behavioural line, with the helper left in place, puts 7
tests in the red — which is the thing worth knowing.

## 2026-08-13 — The same regex #152 fixed had a second defect (#154)

**Duration:** ~40 min · **Issue:** #154 · **PR:** #155

#152 taught the heading matcher about fenced code blocks. It never narrowed the whitespace class that lets a match span lines in the first place, and that turned out to be a second, independent way to corrupt the same field.

The pattern separated the hashes from the title with `\s+`, and `\s` matches newlines. So a `#` line with nothing after it — an empty heading, which CommonMark treats as valid — didn't fail to match. It reached forward across the blank line and captured a following paragraph as the chunk's `title`, the field the module docstring designates as a retrieval signal.

The fence guard from #152 structurally cannot catch this. It keys on where the match *starts*, and the match starts at the bare `#`, which is outside every fence. Only the stolen text comes from inside one — which produces the sharpest version of the bug, where an empty heading sitting before a code block takes the fence opener itself as the chunk's title. The general lesson is worth keeping: a guard keyed on where a match begins is blind to where its capture groups end.

My own first fix had a quieter version of the same problem. Making the content group optional wasn't enough, because `.` matches a space, so a line of hashes followed by only spaces still captured a lone space and produced a whitespace-only title. Requiring the first captured character to be non-blank fixed it. That one surfaced from running a table of variants, not from reading the regex.

Blast radius was checked before touching anything: the shipped corpus contains no empty headings, so no committed result file or the snapshot-locked notebook drifts. A test pins that. One deliberate behaviour change — a trailing bare `#` at end of document previously created no section boundary and now does, which is the CommonMark-correct reading.

## 2026-08-14 — two regexes, six lines apart, disagreeing about indentation (#156)

`_HEADING_RE` and `_FENCE_RE` both decide what a line prefix means, they sit
six lines apart in `structure.py`, and they disagreed about leading
indentation — each in the opposite direction from CommonMark. The heading
pattern anchored the hashes hard to column 0 (spec: 0–3 spaces allowed), so a
real heading was missed. The fence pattern accepted `^[ \t]*` (spec: same 0–3),
so a phantom fence opened. Both failures produce the same user-visible symptom:
section boundaries silently disappear and separate sections merge into one
chunk, at exit 0 with no diagnostic. That is exactly what this strategy exists
to prevent.

A heading indented by **one space** merged two sections — 2 chunks became 1,
with the second section swallowed into the first and carrying the first's
title. The 4-space case was correct before, but only by accident, since the
regex allowed no indent at all rather than the spec's 0–3.

The fence side is the severer one. A fence opener indented 4+ spaces is an
indented *code block*, not a fence — but the unbounded indent class opened a
span anyway, and nothing closes a fence that was never really opened, so the
phantom span ran to end-of-document. A three-section document containing a
single indented backtick line collapsed to **one** chunk, destroying two real
headings. One occurrence anywhere kills the whole remainder of a document.

Two smaller defects in the same heading regex polluted `title`, which this
module designates a retrieval signal twice. The lazy content group swallowed
ATX closing sequences (`## Title ##` → `Title ##`, where CommonMark §4.2 says
the trailing hashes aren't content), and under CRLF the end anchor matches
before the newline while `\r` isn't in `[ \t]`, so every heading titled with a
trailing carriage return.

How it was found: #152 and #154 were both fixes to this same heading regex, so
this was a second-order sibling hunt on recently-merged work. Rather than read
the pattern and reason about it, I ran an 18-row variant table through `chunk()`
— setext, closed ATX, seven hashes, no space, 1/2/3/4-space indents, tabs,
backtick and tilde fences, unclosed fence, empty ATX, HTML comment, CRLF — and
printed the titles and chunk counts. Four defects fell out of the matrix; none
were derivable by reading. The general lens: when two patterns in one file both
match a line prefix, diff their prefix classes first.

The fix discipline is worth keeping. The heading side uses `^ {0,3}` —
spaces-only and count-bounded — deliberately *not* `[ \t]*`, because an
unbounded indent class is precisely the bug the fence side had; copying it
across would have traded one defect for another. Tabs are excluded on purpose,
with a code comment saying so, because CommonMark's tab-expansion rules are a
separate problem and half-implementing them would be worse than not claiming
them. The regression that mattered most was making sure the new
closing-sequence branch doesn't cannibalize #154's hashes-only empty-heading
contract; that has an explicit assertion, as does `# C# and F#` (the closing
branch requires preceding whitespace).

No committed artifact moved, and that was verified by grep rather than by hope:
the pinned corpus contains no heading indented 1–3 spaces and no fence indented
4+, so the summary snapshot and canonical fixtures are byte-identical. Worth
stating in the PR — it's the difference between a latent fix and a benchmark
movement.

Two process notes. Appending with `cat >>` to a test file that doesn't exist
yet creates it *without an import header*, and it looked green only because
nothing meaningful was collected — check `git status` for `??` before trusting
a green append. And zsh expanded backticks inside a double-quoted `git commit
-m`; any message containing markdown needs `-F` with a heredoc file.

## 2026-08-19 — the read path was stricter than the write path (#158)

Reading `chunking_lab/metrics.py` top to bottom put three validators side by
side. `_validate_metric_map` and `_validate_count` both do
`isinstance(v, bool) or not isinstance(v, int)`, and `_validate_count` carries
a comment explaining exactly why: "bool is excluded explicitly because it
subclasses int and would otherwise pass the type check." Two hundred lines
further down, `validate_ks` — which *generates* the keys those two validators
later check — does `if not ks` and `if k <= 0` and nothing else. Its
`Sequence[int]` annotation asserted the rest and enforced none of it.

That framing is the transferable part: when a module has a `from_json`
validator and a producer, ask whether the producer can emit something the
validator refuses. Here the answer was yes, which is the strongest form the
finding takes — a writer that produces a file its own reader rejects.

Measured end to end:

```
ks=(True,)   run COMPLETED, json={"True": 0.0}
             from_json(that payload) -> ValueError: invalid literal for int() with base 10: 'True'
ks=(1,True)  run COMPLETED, json={"1": 0.0}   <- the True entry silently vanished
ks=(3.0,)    TypeError: slice indices must be integers   (from scored[:max_k])
ks=('3',)    TypeError from the <= comparison itself, not a ValueError
```

`ks=(True,)` is a mislabelled `recall@1` — `scored[:True]` takes one element —
written under the key `"True"`, and `_render_summary` derives its headers from
`sorted(runs[0].recall_at_k)`, so `results/summary.md` would have grown a
`recall@True` column. `ks=(1, True)` loses an element because
`dict.fromkeys` collapses `True` into `1` (`hash(True) == hash(1)`), which the
dedup's own "no effect for already-unique ks" comment does not cover. And `3.0`
is the reachable float: `json.loads("3.0")` is `3.0`, so a `ks` list from a
config file or notebook cell carries floats without anyone typing a decimal
point.

The type check has to run *before* the sign check, not for tidiness but
because `k <= 0` raises `TypeError` on a `str`/`None` element — the sign check
cannot run until the non-numerics are gone. There's a named test for that
ordering.

One design call is worth recording because it went the *opposite* way from the
same-day fix in llm-eval-harness#204: there I accepted an integral float
(`3.0`) since it is the JSON round-trip shape of an int; here I reject it. The
difference is that this module has a sibling read-path validator,
`_validate_count`, which rejects `3.0` for `n_queries` — and the write path
that generates the matching keys must not hold a different opinion from the
read path that checks them. When a sibling has already decided, follow it.

The CLI is unaffected: `scripts/run_matrix.py` parses `--ks` with `int(k)`.
That's pinned with a test so nobody later "fixes" the CLI by loosening this
guard instead.

One hunt came back empty first and is recorded so it isn't repeated. A 16-row
markdown variant table through `StructureAwareStrategy` — CRLF, CR-only, tilde
fences, fence indents 0–4, info strings, nested backtick runs, tabs after
hashes, ATX closing sequences, setext headings, heading indents 3 and 4 — is
entirely correct after #157. The only two divergences are CR-only line endings
(`re.MULTILINE` only knows `\n`, so the whole document is one line and the
title becomes the entire body) and unrecognised setext headings. Both were
judged too marginal to file: CR-only endings are vanishingly rare, and the
module docstring commits to ATX.

## 2026-08-20 — an unmeasured cell was published as 0.000 (#160)

`_render_summary` derived its column set from one of the two metric maps —
`sorted(runs[0].recall_at_k)` — and then rendered *both* with `.get(k, 0)`.
Two operands, one derivation.

What actually found it was reading the fix comments already in the file and
asking whether each still describes the current code. `#76`'s comment says
hardcoding 1/3/5 made the renderer ignore a non-default `--ks` and "the table
showed 0.000 for cells whose JSONs held real values". That sentence was still
true — `runs[0].recall_at_k` had simply taken the hardcoded list's place. `#76`
narrowed the derivation; it did not close it.

The observable is a fabricated benchmark number. Two runs evaluated at
different `k`:

    | fixed     | 100 | 0.500 | 0.600 | 0.400 | 0.450 | 12 |
    | recursive | 100 | 0.000 | 0.000 | 0.000 | 0.000 | 12 |

`recursive` really measured `recall@5 = 0.90` and `snippet-hit@5 = 0.88`. The
table says it scored zero on everything, so a reader concludes the strategy
failed rather than that it was evaluated at a different `k`. That lands in the
D-009 summary artifact, and handoff §10 forbids invented benchmark numbers.

Reachability didn't need arguing — the repo had already accepted it three
times. `_render_summary` carries a pipe escape, a newline collapse and a
backtick note, each justified in its own comment by "a `RetrievalRun` loaded
from external JSON via `from_json`".

There were two distinct failures and keeping them apart mattered. A *single*
run whose two maps disagree is incoherent — one strategy, one query set, one
`ks` — so `from_json` rejects it at the seam. But *separate* runs at different
`k` are legitimate, each internally coherent, so the renderer has to represent
them honestly rather than reject them. A single fix would have been wrong for
one of the two cases.

Of the two renderer changes, the placeholder matters more than the union.
Widening `ks` stops real values being dropped; the em dash stops fabricated
ones being invented. `.get(k, 0)` publishes a number for a measurement never
taken, and `0.000` reads as a measured floor. Anywhere a default fills a
reporting cell, the question is whether that default is distinguishable from a
real measurement. It needs a liveness companion too: a strategy that genuinely
scored 0.0 must still show `0.000`, or the fix has traded a false number for a
false absence.

One process note: my first verification checked whether the em dash appeared
anywhere in the rendered string and reported `True` for the canonical table.
The em dash is in the prose note above the table, not in a cell. The shipped
tests use a `_data_rows` helper that excludes the header, separator and prose.

**Why this work, this session:** the static `priority:high` queue was globally
empty; this came from reading the existing fix comments in `run_matrix.py`.

**Open questions / blockers:** none. Noted and left alone: `mypy` reports two
pre-existing `no-redef` errors in `strategies/recursive.py`, confirmed present
on `main`.

**Next session:** the untiebroken-sort lens is closed in this repo —
`metrics.py` already sorts on `(-score, source_doc_id, start_offset,
end_offset)`, a full content tiebreak from `#69`/`#68`.

## 2026-08-20 — second pass on #160: the stdout line had it too

The same post-fix sweep that caught `embedding-model-shootout`'s renderer also
returned `run_matrix.py:345-346` — the per-run line printed to stdout, which
used `.get(top_k, 0)` on both metric maps. My table fix never touched it. Two
repos in one run had a sibling site I'd shipped around, which makes "grep the
whole portfolio for the pattern you just fixed" worth doing every time.

This one is genuinely unreachable: `evaluate_strategy` is called with `ks=ks`
three lines earlier and builds both maps from it, so `max(ks)` is always a key.
I changed it anyway, because stdout is a publication surface like the summary
table and a dead default is a latent fabrication — a `KeyError` naming the key
is the better failure if that invariant ever changes.

What keeps that from being churn is pinning the invariant. A test asserting
that `evaluate_strategy` keys both maps by exactly `ks` is what makes the
direct index provably safe rather than assumed safe, and it turns "I didn't
change that one" into a recorded decision that fails if someone breaks it.

The AST lock lesson transferred correctly this time — I wrote this one as a
parse from the start, because the `embedding-model-shootout` version had
already failed on prose that quoted the old expression.

**Why this work, this session:** same issue, caught by sweeping for the pattern
after shipping rather than before.

**Open questions / blockers:** none.

**Next session:** unchanged.

---

## 2026-08-21 — a character you can't see, reported as a measurement (#162)

The queries file validator was careful about empty fields. Its comment even
explained the subtlety: it checks `not value.strip()` rather than `not value`,
because a field of pure spaces is as corrupting as an empty one — an
`expected_snippet` of `"   "` matches any chunk with three spaces in a row and
makes snippet-hit read a meaningless 1.000.

That reasoning is correct. It's also incomplete, and the gap is a whole class of
character rather than one stray case. `str.strip()` removes every codepoint
Python considers whitespace, which is more than you'd guess — non-breaking
space, ideographic space, narrow no-break space all go. What it doesn't remove
are the Unicode *format* characters, the ones `isspace()` deliberately excludes:
zero-width space, the byte-order mark, word joiner, soft hyphen. They are
invisible when rendered and they survive stripping.

I found it by printing `isspace()` and `strip()` for eleven invisible candidates
side by side rather than testing one character and reasoning. The split fell out
immediately — six removed, five survive — and the five survivors turned out to
be exactly Unicode category `Cf`. That's what turned the fix from a blocklist of
characters I happened to think of into a principled rule.

What it does to the numbers is the part worth remembering. One golden query, a
two-document corpus, changing nothing but the golden data: a trailing zero-width
space on `expected_doc` takes recall@3 from 1.000 to 0.000, and the CI validator
calls the file clean. Only *one* axis moves — snippet-hit stays at 1.000 —
which is precisely what makes the row look like a real measurement instead of a
broken one. And because the corruption lives in the golden data rather than in
any strategy, recall reads 0.000 for every strategy in the matrix at once, so
the comparison stays internally consistent across the very comparison this lab
exists to make. A defect that moves all the rows equally is much harder to spot
than one that moves a single row.

This is a direct sibling of #160, shipped here yesterday, which stopped an
*unmeasured* metric cell being published as 0.000. Same confusion, reached
through the golden data instead of through a missing key. When a fix closes one
route to a false zero, the question to ask next is what other route produces the
same number.

I didn't have to guess whether this data really carries such characters. This
repo already fixed a BOM at the *start* of this exact file (#93), and
`load_corpus` documents that it tolerates a leading BOM too — both because
Notepad and spreadsheet exports emit them. A BOM inside a field value comes from
the same paste. The file-level case was handled; the field-level case wasn't.

Two things are deliberately left out, each with its own test so a later reader
doesn't "tidy" them in. `question` is excluded, because it's only ever embedded
and never compared, and left-to-right and right-to-left marks are legitimate in
Arabic or Hebrew question text. Category `Cc` is excluded, because a newline is
`Cc` and a snippet spanning a line break is perfectly normal — a rule about
invisible characters must not quietly swallow newlines. And it rejects rather
than normalizes: silently repairing golden data is the wrong default for a
measurement lab, and the author should see which codepoint they pasted.

The error message got more attention than usual for the same reason the bug
exists: the character is invisible in the author's editor, so a message that
echoes the field back looks identical to a correct one. It names the codepoint,
its Unicode name, and its index.

Also examined and found clean: the five chunking strategies. Twelve hand-built
inputs plus eight hundred fuzzed documents — four thousand invocations — checked
against four invariants: that `source[start:end] == chunk.text`, that no
codepoint of the source is left uncovered, that chunks come back in ascending
order, and that nothing raises. Zero failures. That module is solid and isn't
worth re-sweeping.

---

## 2026-08-24 — Issue #164: the `no-redef`, and the gate that should have caught it

**What got done.** The issue had two halves, and the second turned out to be the
substantive one.

**Half one: was it masking anything?** The honest way to answer that is to
measure, not to read the branches and conclude. Before touching anything, ran a
32-row invariant table over `RecursiveStrategy` — 8 texts (paragraph-separated,
one 250-character unbroken word, no-separator, sentence-heavy, mixed,
leading/trailing separator, non-ASCII) × 4 `chunk_chars` values (5, 17, 40, 800)
— checking that every chunk's offsets address its own text, that the chunks
concatenate back to the input exactly, that none exceeds the budget, and that
none is empty:

```
0 of 32 rows violate an invariant
```

It masked nothing. That table now ships as a test, because a report that
something is fine is only worth anything if it is backed by something that keeps
being true, and the offset round-trip is the property this strategy actually has
to hold — a chunk whose offsets don't address its own text is a citation
pointing at the wrong span.

**The fix is a dedupe, not a rename.** The `no-redef` was three
`out: list[tuple[str, int]] = []` annotations in one function, and *two of the
three branches were byte-identical* (`if not separators:` and `if sep == "":`
both brute-force split at `chunk_chars`). Renaming a variable would have
silenced mypy and left the duplicated rule in place — the shape that bites by
diverging later on the half that matters. Extracted `_brute_force_split`, and
pinned "the two entry paths agree" as a test rather than trusting the refactor.

**Half two: the gate (D-013).** The issue asked whether mypy should join this
repo's CI, "given `llm-eval-harness` runs one under D-016". It should, but the
rationale doesn't transfer wholesale, and that distinction is the interesting
part. `llm-eval-harness` (D-016) and `llm-cost-optimizer` (D-014) both justify
their gate by shipping a `py.typed` marker — their annotations are a downstream
contract, so drift breaks a consumer. `chunking_lab` ships no marker. What
applies here is **latent green** rot instead: the annotations were already
written, nothing machine-checked them, and #164 is the proof rather than the
hypothesis — the two errors sat there while CI was green the whole time, and
were found by someone running `mypy` by hand while working an unrelated issue.
That is not a discovery mechanism.

Wired into *both* the CI lint job and `tests/test_mypy_clean.py`, both invoking
a bare `mypy` so all three of the test, the CI step, and a developer's terminal
read the same `[tool.mypy]` config. A CI step alone means the failure arrives
after pushing; a test alone can be bypassed by a pytest scope change; and a test
that passed its own file list would be checking a scope nothing else uses.

**One subtlety worth carrying.** `warn_unused_ignores` makes an inline
`# type: ignore` a time bomb. `embedder.py` carried
`# type: ignore[import-not-found]` on the optional `sentence_transformers`
import — which becomes an *error* the moment someone installs the `[sbert]`
extra. A per-module override is stable across both states, so the inline ignore
was removed and its absence pinned as a test.

**Anti-vacuous check worth repeating.** Reverting `chunking_lab/` makes the new
gate fail — so it demonstrably catches the exact bug it was filed for. The
offset invariant tests pass both ways, which is correct and honest: their job is
to document that nothing was masked, not to fail.

**Stated, not papered over.** `scripts/` and `tests/` are outside the gate.
`mypy chunking_lab scripts tests` fails before checking anything with
`Source file found twice under different module names: "run_matrix" and
"scripts.run_matrix"`, which wants an `__init__.py` or `--explicit-package-bases`
decision of its own. Filed separately.

**Tests.** 169 new; suite 643 → 812 green, ruff clean, mypy clean.

## 2026-08-25 — two strategies accepted `bytes` and produced byte offsets (#167)

**What got done.** `Chunk`'s docstring states this module's central invariant:
offsets are Unicode *codepoint* offsets, "NOT byte offsets … on multibyte text
these differ from byte offsets". `FixedSizeStrategy` and `RecursiveStrategy`
accepted `bytes`, and when they did they produced byte offsets — for
`'Café résumé — 日本語'.encode()`, a chunk whose `text` field held a `bytes`
object and whose offsets were `[0, 28)` against a string of 17 codepoints. Across
the five strategies there were three different exception types for the same bad
input, and `source_doc_id` was unvalidated on all five. One shared
`check_chunk_input` now sits beside `Chunk` and the `Strategy` protocol.

**The lens came straight from the previous issue.** `vector-search-at-scale#131`,
shipped twenty minutes earlier, was five backends implementing one Protocol with
divergent `ingest` guards. This is five strategies implementing one Protocol with
divergent `chunk` guards. N implementations of one interface is a standing
invitation — and a clean constructor tells you nothing about the method.

**It paid in a repo I had already hunted twice, empty, this same run** — loader
versus validator parity (20 of 20 agreeing) and offset invariants (0 violations
over 5 strategies × 18 texts). Two empty hunts mean those two axes are exhausted,
not the repo.

**And the sharpest part is that my own earlier empty hunt tested the very
invariant this breaks.** I ran offsets over five strategies and eighteen texts and
got zero violations — because every text I passed was a `str`. `#80`'s shipped
`test_offsets_are_codepoint_not_byte_offsets` has exactly the same blind spot. An
invariant test is only as wide as its input types.

**A plan correction, posted publicly.** The plan deferred `text=None`, but an
`isinstance` check rejects it naturally, and preserving the old zero-chunk
behaviour would have meant writing a carve-out that *codifies* "None is an empty
document". A carve-out preserving a questionable behaviour is worse than either
choice. `text=""` still yields zero chunks on all five, unchanged and pinned.

**Open questions.** None. `Chunk.__post_init__` type validation as defence in
depth for direct construction is a separate, smaller question.

**Tests.** 66 new. Neutering both `isinstance` lines turns 50 of 66 red while
every control and empty-string row stays green. Suite 812 → 878 green, ruff and
mypy clean; no committed artifact or published number moves.

## 2026-08-26 — the key axis was `int(k)` and three docstrings said otherwise (#169)

**What got done.** `to_json` writes metric-map keys as `str(k)`; `from_json` read
them back with a bare `{int(k): v for k, v in ...}`, and `_validate_metric_map`
walks `.items()` inspecting only `v`. `_coerce_metric_keys` now requires the
canonical spelling and delegates the range check to `validate_ks`.

**The method was the portfolio sweep for a pattern I had just shipped.**
`rag-production-kit#188`, closed twenty minutes earlier, was a dict comprehension
that transforms only `v`. Grepping all twelve repos for that shape landed on two
with the identical `{str(k)}` / `{int(k)}` pair. Fifth run in a row this has been
the highest-yield method.

**The sharper question than the grep: is the read transform the inverse of the
write transform?** `str(k)` and `int(k)` look like a pair. `int()` accepts leading
zeros, surrounding whitespace, a leading `+`, `_` digit separators, and — the one
I did not expect — **non-ASCII decimal digits**. `int("٥")` is 5. So a JSON key no
ASCII keyboard produced collides with `"5"`, silently overwriting a real
measurement.

**A coercion can hide the guard that runs after it.** `#160` compares
`recall.keys() != snippet.keys()` *after* the `int()` coercion. With
`recall_at_k = {"5": .9, "05": .1}` collapsing to one key, the two maps agreed,
so the guard written to catch exactly that mismatch passed and the run loaded
clean with a measurement gone. Worth asking of any guard: what runs before it,
and can that thing manufacture the guard's passing condition?

**The best structural move was making collisions impossible rather than
detected.** Requiring `str(int(key)) == key` means two distinct canonical
spellings cannot coerce to the same int, so no separate collision check exists to
get out of sync. When a coercion can collide, constrain the input to the
coercion's own image.

**Three docstrings pointed at each other and none at the code.** `from_json`
claims "loud … on both the key and the value axis"; `_validate_metric_map` says
it is "matching the loud-key contract of `from_json`"; and `validate_ks` (#158)
justifies its own existence by saying "the *read* path in this same module
enforces it fully for the very fields these `k` become". A circle of citations is
not a guarantee — follow it to a line of code.

**And the write-side guard supplied the severity argument.**
`evaluate_strategy`'s comment already says `k=0` "silently produces
`recall@0=0.0` always" and `k<0` "silently miscounts". `from_json` accepted both
from a file, and `_render_summary` builds its columns from the loaded keys, so a
`recall@-3` column could reach the tracked `results/summary.md`.

**A test technique worth reusing.** `test_the_range_rule_is_shared_not_restated`
monkeypatches `validate_ks` to a no-op, asserts the bad k gets through the
*reader*, then restores it and asserts refusal. That asserts the call graph, not
just the behaviour — so a future copy-paste of the rule fails the test rather
than passing it.

**Sibling, filed separately.** `embedding-model-shootout`'s `sweep.py` has the
identical pair at lines 169 and 252. It gets its own issue and its own
measurement rather than a cross-repo reach here.

**Tests.** 40 new. Neutering the canonical-spelling check turns 23 red, the
`validate_ks` delegation 4, with no control affected in either. The table guards
itself: every non-canonical row asserts both that `int()` accepts it and that
`str(int(k)) != k`, so a row drifting into the already-rejected `invalid literal`
class fails loudly instead of passing and proving nothing. Suite 878 → 918 green,
ruff and mypy clean; no committed artifact or published number moves.


## 2026-08-27 - #171: a true reason for an over-broad exclusion

`#162` rejected invisible Unicode format characters from the matched golden-query
fields, because one of them silently turns a published `recall@k` into `0.000`
that reads exactly like an honest miss. It excluded the control category on a
single stated reason: a newline is a control character, and a snippet spanning a
line break is normal.

The reason is true. That is what makes it hard to catch. Re-reading it confirms
it, and confirming it feels like checking. The question that breaks it open is
arithmetic: the reason names a Unicode *category*, categories are enumerable, so
how many of its members does the reason actually reach? Sixty-five members, ten
reached. The other fifty-five - NUL, BEL, ESC, DELETE, the whole C1 block - are
invisible, survive `.strip()`, and have no business inside an id, a filename or a
snippet. On the same harness `#162` itself used, each of them produced a
confident `0.000` on both axes while the validator reported the file CLEAN.

The fix is a partition rather than a list: reject a control character that
`str.isspace()` does not recognise. Hand-listing NUL, ESC and friends would have
reintroduced the exact defect being fixed - a rule as wide as whoever wrote the
examples instead of as wide as the property. And the proof that this is a scope
correction rather than a reversed decision is that the test which pinned the
original exclusion passes unchanged: nothing the newline argument covered was
taken away.

The name was part of the bug. `find_format_char` made "format characters" read
like the whole rule to every later reader, including whoever wrote `#162`. The
finding code it has always emitted is `invisible_char_{field}` - the code was the
accurate half all along. When a function and its own output disagree about what
it does, the output is usually right, because the output is what somebody reads.

Two process notes, both the same lesson from opposite directions. Writing about
invisible characters is how you ship one: earlier today a surrogate escape in a
non-raw docstring became a real surrogate and broke an import, and here a literal
control character in a shell command got the whole command rejected - twice,
including the step that was supposed to write the file, so the next step then
failed on a missing file. Build them from `chr()` and assert the text is ASCII
before sending it. And `git stash` without `-u` leaves a new untracked test file
in place, so the baseline run fails to collect and reports "1 error" - which is
not a test count.

## 2026-08-28 - issue #165: the collision blocking the type gate was a real bug

The gate was scoped to the package because the wider invocation did not merely
report errors in `scripts/` - it stopped before checking anything, saying the same
source file was found twice under two module names. The issue framed that as a
layout question with two possible answers, and asked for a decision between them.

Measuring first changed the answer. Neither option addresses the actual problem,
because mypy was reporting something true. The test suite really did import
`scripts/run_matrix.py` under both names - four places did a `sys.path` insert and
imported it bare, everything else imported it through the `scripts` package. Python
treats those as unrelated modules, so the file's body runs twice and a monkeypatch
on one copy cannot reach the other. Nothing was failing, but only because each
group of tests happened to patch and call the same copy. That is a property of
which tests currently exist, not something anyone had enforced.

So the fix is two halves. The configuration keys make the mapping unambiguous, and
normalizing the four bare imports removes the duplicate. Either alone leaves the
other problem standing, which is worth stating because the issue offered them as
alternatives. Adding an `__init__.py`, the other suggestion, would have changed how
the script resolves when run directly and would not have removed the duplicate.

Once the gate could run it found exactly one real error in `scripts/`: a type-ignore
comment that had been dead all along, on a name that is defined unconditionally. It
was removed rather than silenced - and the mypy config's own comment already argued
against inline ignores for exactly that reason. The script was simply out of scope,
so nothing had ever checked it.

Two smaller lessons. My first version of the guard that forbids re-adding `scripts/`
to `sys.path` searched for a substring, found that substring in its own source, and
reported itself as the offender; rewriting it as an AST walk for a real call fixed
it and correctly ignores the equivalent code I hand to a subprocess as a string. And
the architecture doc's path lock caught me writing about `scripts/__init__.py` in
backticks - a path I had deliberately declined to create. I reworded rather than
adding it to the exemption list, which is meant for future artifacts, not rejected
ones.

I left `tests/` out of the gate, but the issue's complaint was that nobody knew what
exclusion was hiding, so I measured it: twelve errors, enumerated by class in a
follow-up. One of them needs a new dev dependency, which is why it is not riding
along here. And running the same probe across the portfolio found the identical
collision in `llm-cost-optimizer`, filed there rather than fixed in a second pull
request against a repo that already has one open tonight.

## 2026-08-31 — Issue #174: `tests/` joins the mypy gate
**Duration:** ~1 session block · **Branch:** `session/2026-08-31-0750-issue-174`

- D-014 deferred `tests/` for two stated reasons — a dependency change, and two findings that needed reading as possible test bugs. Both are settled. Measured fresh, the count was **11**, not the 12 the issue's table quoted: one of its four "unused ignore" rows was the `scripts/`-side one D-014's own PR had already fixed.
- `types-PyYAML` goes in the `dev` extra rather than a `yaml.*` override, because the override is silencing and there is nothing to annotate at the call sites — the untyped thing is the library. Unpinned, like every other dev dependency here.
- **The finding worth keeping:** `notebooks/_build_notebook.py` was imported bare from two test files after a `sys.path` insert — the identical one-file-two-names shape D-014 had just fixed for `run_matrix`, in a second script directory D-014's guard could not see, because that guard hardcoded `scripts.run_matrix` and matched the literal string `"scripts"`. It is renamed to `test_script_module_identity.py` and now discovers the directories and their modules from `git ls-files`.
- Two suppressions were kept, because the input really is deliberately ill-typed. In one of those cases the enclosing test function was *annotated* rather than the ignore deleted: mypy skips the body of an unannotated function, which is the only reason that ignore read as unused — deleting it would have "fixed" the error by leaving the line permanently unchecked.
- mypy: 11 errors in 9 files → clean over 48. Suite 1300 → 1303 green. Recorded as D-015.

**Why this work, this session:** it was the repo's only non-decision-gated open issue, and it was the half D-014 explicitly split out for a separate review.

**Open questions / blockers:** none. `--check-untyped-defs` stays off — that is a strictness change to D-013's baseline, not a scope change, and it would land an unknown number of new errors.

**Next session:** #144 remains, and is a decision-revisit gated on JT.

## 2026-09-01 — Issue #176: five strategies, six doors
**Branch:** `session/2026-09-01-0747-issue-176`

- `check_chunk_input` was added so the five chunking strategies could not
  disagree about what they accept, and its comment said it was "called at the
  top of all five `chunk()` methods." The count of strategies was right; the
  unit was wrong. Late chunking has a second entry point, `chunk_with_vectors`,
  which its own sibling delegates to and which the module docstring tells you to
  use — and it was not guarded.
- That is the road the shipped evaluator takes. Given a document whose filename
  is a `Path` rather than a string — the likeliest mistake, since the field is
  built from `path.name` — four strategies raised a clear error and late
  chunking quietly reported recall 0.0 while simultaneously reporting that it
  had retrieved the right snippet. Recall is the number this repo publishes.
- The guard moved to where the callers actually are, but the more durable half
  is the test: it now *discovers* every chunk-producing method from the
  strategies' return annotations rather than listing them, with three separate
  arms guarding the discovery itself — including one that fails if the number of
  entry points ever equals the number of strategies again, which is exactly the
  state this shipped in.

**Why this work, this session:** the repo's only open issue is a decision
revisit, so the session hunted. Ranking the strategy modules by issue traffic
put `recursive.py` first; it survived a 30,000-case brute-force search of its
offset and content invariants, and the shared guard it imports is where the
defect was.

**Open questions / blockers:** none. `Document` still declares `filename: str`
and `text: str` and validates neither — the strategy boundary now catches it for
all five, which is what #167 intended, but the dataclass itself is a second seam
and a different contract question.

**Next session:** #144 (notebook snapshot lock) still needs a decision from JT.

## 2026-09-02 — #178: an unencodable `--out` exited 1, the code that means "findings"

`io_utils._cap_base_for_temp` shortens a destination's basename before it goes
into the temp filename `.<base>.<random>.tmp`. Its comment says "Budget is in
BYTES (NAME_MAX is a byte limit)", and that is true. The code under it counted
`base.encode("utf-8")` with the strict error handler, which is a *different*
set of bytes from the ones NAME_MAX limits.

The two counts agree for every name that is valid UTF-8. They disagree for the
rest by raising. POSIX path bytes — and `sys.argv` — decode through
`surrogateescape`, so a byte that isn't valid UTF-8 arrives as a lone surrogate
in U+DC80–U+DCFF, and strict encoding refuses it. `validate --out
$'report\xff.txt'` was enough: the cap raised `UnicodeEncodeError` before it
ever got as far as measuring anything.

**In the sibling repos an uncaught write failure is noise. Here it is a wrong
answer.** `UnicodeEncodeError` is a `ValueError`, so `validate`'s
`except OSError` guard missed it, and the interpreter's uncaught-exception path
exits **1** — which in this CLI is not "an error" but *the corpus has
findings*. The guard's own comment says exactly what it exists to prevent: a
write failure "colliding with the 'findings' code and breaking the documented
'0 clean / 1 findings / 2 I/O error' contract". A gating CI job reads "your
dataset has findings" over a byte in the filename it was told to write to.

Measured against a corpus that is provably clean — the same single valid row
the existing `test_cli_clean_queries_exit_zero` asserts exits 0 — the pre-fix
run returns rc 1 with a `UnicodeEncodeError` traceback. Reusing an input whose
honest exit code is already pinned is what makes the new test meaningful: on
that input, 1 can only be the crash.

The fix is one line: measure with `os.fsencode`, the filesystem encoding plus
its own error handler, which is exactly what the kernel receives. It returns
the identical number for every valid-UTF-8 name, so no name that worked before
changes budget, and it never raises.

`scripts/run_matrix.py` has the same single-arm guard twice, but its basenames
are derived (`{prefix}__{strategy_name}.json`) — the operator controls only the
directory, and `_cap_base_for_temp` only ever sees `target.name`. No argv road
reaches it; it picks up the fix through the shared helper anyway.

**On testing.** The host must not decide the verdict. ext4 accepts any non-NUL
byte in a filename, so on CI the write succeeds and the exit is 0; APFS
validates UTF-8 and returns `EILSEQ`, so it is 2 through the existing guard.
Both are correct statements about the corpus. What is asserted is "never 1, and
if nothing was written it is 2". The pure-function half is a variant table over
short/long crossed with ASCII, multibyte, surrogate-bearing and mixed,
asserting the capped name is a character-boundary prefix, within budget, and
**maximal** — that last one because a cap returning `""` for everything
satisfies the first two.

Reverting the single measurement line turns 9 of the 15 new assertions red and
leaves the 6 encodable-name controls green.

**Why this work, this session:** found by grepping the portfolio for
`_MAX_TEMP_BASE_BYTES` after hitting the same defect in `llm-eval-harness#226`.
Nine repos carry a verbatim copy of this helper; the line is the same every
time, and the work per repo is establishing what the local write-seam callers
catch and what the leaked exit code *means* in that CLI.

**Open questions / blockers:** none.

**Next session:** the remaining copies live in `prompt-regression-suite`,
`embedding-model-shootout`, `vector-search-at-scale`,
`python-async-llm-pipelines`, and `mcp-server-cookbook`'s
`filesystem-sandbox-py`.

## 2026-09-04 — Issue #180: the numeric-field rule was missing at four construction boundaries
**Branch:** `session/2026-09-04-0734-issue-180` · **PR:** #181

#29/#31 put `isinstance(x, int) and not isinstance(x, bool)` on nine
strategy-constructor fields, and `metrics._validate_count` states the same rule
on `RetrievalRun.from_json`'s read path. Four dataclasses had neither.

I filed the issue claiming `Chunk` was *the* boundary the sweep missed. Writing
the test as a **discovered** population rather than a hand-written list proved
that wrong immediately: it found five more fields, on `RetrievalRun`,
`ValidationFinding` and `ValidationReport`. I had hand-counted and been wrong by
exactly the mechanism the issue was about. Then the discovery turned out to have
the same bug one layer in — it walked fields annotated `int`, which is why it
missed `RetrievalRun.wall_clock_ms`, a `float` with the identical asymmetry
whose bool case an *existing* test had already measured rendering as a
fabricated 1 ms in `results/summary.md`. Widening the walk to `int` or `float`
gives the honest count: eleven fields across four classes.

The sharpest evidence is a round trip. `RetrievalRun(n_queries=True, ...)`
constructs fine, `to_json` writes `"n_queries": true`, and its own `from_json`
then raises `ValueError: n_queries must be an int; got True`. A writer that
emits what its own reader rejects — and the rule was already written down, just
only on the read side.

The fix is one shared definition in `chunking_lab/_fields.py` rather than a
fourth copy; `_validate_count` delegates to it and keeps its name and its
read-path call site.

Seven existing tests broke, and they were the interesting part. They exist to
lock the *harm* so the guard tests can't go vacuous, and their module docstring
states the premise "direct construction bypasses the loader" — which is exactly
what this closes. Rather than delete that evidence I moved them onto an
attribute-compatible stand-in: `_render_summary` only reads attributes, so what
it publishes is pinned unchanged, and the reason is recorded at the moved row.

One process note worth keeping: my first full-revert check reported zero
failures and I nearly wrote the new tests off as vacuous. The revert script had
*deleted* the guard lines, leaving three empty `__post_init__` bodies, so the
suite failed to collect and a grep for `FAILED` matched nothing. Replacing each
call with `pass` instead gives 42 red.

Two thorough hunts came back empty before this one and are recorded so they
aren't repeated: the structure chunker survived 24 000 property-test cases, and
the entry-point guard discovery from #176 is genuinely solid.

## 2026-09-07 — Issue #182: the half-fix #181's own comment warned about
**Duration:** ~24 min · **Branch:** `session/2026-09-07-0758-issue-182`

- #181 added the write-side half of the field rules and its comment said
  "guarding two of the three numeric fields would be the half-fix this issue is
  about". It guarded three of three **scalar** numeric fields and left the two
  **map** fields — `recall_at_k` and `snippet_hit_at_k` — which carry more
  read-side validation than any scalar in the class: key type/sign, value
  type/finiteness/range, and cross-map key-set parity.
- Sixteen shapes constructed, serialised, and were then rejected by
  `RetrievalRun.from_json`. And the harm needs no round trip: `run_matrix.py`
  renders `results/summary.md` from the in-memory runs, so a `nan` recall was
  published as a literal `nan` cell.
- Fixed as **one** function over the pair, called from both paths. A second copy
  is exactly what produced #180, #181 and #182 — three instances of two paths
  describing each other instead of sharing a rule.
- **The drift neighbour passes every behavioural assertion.** Copying the checks
  into `__post_init__` satisfies all sixteen rows and every message comparison.
  Only the two structural tests catch it: an AST check that both call sites name
  `_validate_metric_maps`, and a check that the parity message appears exactly
  once in the module.
- One row is exempt from the same-message assertion, and the exemption is itself
  tested: a bool key genuinely cannot match, because `to_json` has already
  written `str(True)` as `"True"` before the reader sees it.

**Why this work, this session:** csl's only open issue is JT-gated, so the hunt
was the work — and the entry point was the PR merged in this same session's
Phase A (#181), whose own wording pointed at the fields it missed.

**Open questions / blockers:** none.

**Next session:** `QueryResult` has no `__post_init__` and an unenforced "Length
matches" comment on `snippet_hits_in_rank_order`. Not filed: no shipped consumer
reads a `from_json`-built `QueryResult`, so it is genuinely low priority.

## 2026-09-08 — Issue #184: the invariant that lived in a comment
**Duration:** ~25 min · **Branch:** `session/2026-09-08-1455-issue-184`

- `QueryResult` was the last construction boundary in `metrics.py` with no rule
  at all, and its invariant was stated in a field comment — "Length matches
  `retrieved_doc_ids_in_rank_order`" — enforced on neither path.
- Measured: eight shapes constructed *and* survived `to_json` → `from_json`
  unchanged, including flags shorter than the ids, longer, empty against two
  ids, and `(1, 0)` / `("yes", "no")` / `(None, None)` / `(1.0, 0.0)` in a field
  annotated `tuple[bool, ...]`.
- **The constructor turned out to be the shared definition for free.**
  `from_json` builds through `cls(...)`, so `__post_init__` is the one door —
  the thing #180, #181 and #182 each had to arrange by hand with a module-level
  validator called from both sides. The only work left was asserting nobody adds
  a second door, and that assertion is load-bearing: the copy-into-`from_json`
  neighbour passes all nine read-path rows and is caught only by the nine
  construction rows plus the AST test.
- **`bool`, not `int`, and the neighbour proves why.** `isinstance(flag, int)`
  reads as a type check and accepts exactly the value the rule rejects, because
  `True` is an `int`. `any()` and `sum()` treat `1` and `True` identically, so
  an int flag is invisible to every consumer that would otherwise catch it.
- The scope boundary is pinned by a test rather than a comment: the `str` fields
  stay unchecked because `RetrievalRun` does not type-check `strategy_name`
  either, and `test_the_str_fields_are_deliberately_unchecked` constructs both
  to say so.
- Four neighbours built and run — no `__post_init__` (22 red), length check only
  (13 red), `isinstance(flag, int)` (6 red), rules copied into `from_json`
  (12 red). Suite 1495 → 1526.

**Why this work, this session:** csl's only other open issue is a JT-gated
`decision-revisit`, and this one is the direct sibling #182's own close note
named as still open.

**Open questions / blockers:** none.

**Next session:** nothing outstanding in `metrics.py`'s construction boundaries —
all four now carry a rule.

## 2026-09-09 — Issue #186: the numeric axis was complete and the container axis was never started
**Branch:** `session/2026-09-09-0819-issue-186`

`RetrievalRun.from_json` has guarded four containers since #114/#118, each with
a comment about a raw `TypeError`/`AttributeError` "escaping the documented
`KeyError`/`ValueError` loud contract". That phrase appears four times in one
method. `__post_init__` guarded every numeric field — #180, #181, #182 closed
those one at a time, each quoting the previous one's hazard — and no container
at all.

Six shapes constructed and then raised exactly those types out of `to_json`.
Two round-tripped silently, and those are why this was worth an issue:
`notes="chunk overlap looks high"` became 24 single-character notes, because
`to_json` writes `list(self.notes)`. `from_json`'s guard for that very field
names the harm — "a JSON string silently char-splats into a per-character list"
— and calls itself "the last list container built via `list(...)` on the *read*
path". The identical `list(...)` on the write path was never asked about.

This is the second time today a serializer's own coercion laundered the bug;
`llm-eval-harness` had `tags="urgent"` becoming six tags a few hours earlier.
Both times the fix was to check the field, not the payload.

`from_json` keeps its own container guards, and they are not redundant with the
new write-side ones: the coercion between them launders the error, because
`list("abc")` is a perfectly good `list[str]` by the time the constructor sees
it. That is exactly the kind of redundancy argument a later reader deletes, so
there is a test that *runs* the claim rather than asserting it in prose.

The most useful thing was building the copy-instead-of-share neighbour: inline
both rules in `__post_init__` rather than calling the shared validators. It
passed all 1555 tests. That is the fourth time today — across four repos — that
a behavioural suite could not distinguish one definition from two identical
ones. It is caught now by five structural arms and nothing else, counted over
AST string literals excluding docstrings rather than raw source text, because a
raw `.count` false-hits the day someone quotes a message in a comment
explaining the fix. My own comment block does.

#184's scope line still holds and is restated rather than assumed: it excluded
the plain `str` fields because `RetrievalRun` does not type-check
`strategy_name` either. That reason is about scalar `str` fields and says
nothing about containers, which `from_json` does guard.

**Why this work, this session:** the repo's only open issue was maintainer-gated,
so the hunt was the work, and the surface was the PR this same run merged during
Phase A — whose own docstring named its deliberate scope exclusion, which is
where the container question came from.

**Open questions / blockers:** none.

**Next session:** `QueryResult.retrieved_doc_ids_in_rank_order`'s element types
are the remaining open question, and they sit on the boundary #184 drew — a
`tuple[str, ...]` is a container, but its elements are the scalar `str`s that
exclusion is about.

---

## 2026-09-10 — a class can guard its contents and not its container (#188)

**Focus:** `QueryResult.__post_init__` in `chunking_lab/metrics.py`.

**What got done.** #187, merged at the top of this run, gave
`RetrievalRun.__post_init__` the container guards its own `from_json` had
carried since #114/#118, and stated the finding as a shape: `from_json` guarded
four containers, each with a comment naming the harm, and `__post_init__`
guarded zero. `QueryResult` is the same table one class up. Its `from_json`
guards both container fields and names both harms verbatim; its `__post_init__`
checked the *elements* — the bool flags — and the *length parity* between two
parallel arrays, and never asked what kind of thing holds them.

Two things make this sharper than the version it was inherited from. The raw
`TypeError`s came out of the guard method *itself*: `len()` and `enumerate()`
are called before either `raise ValueError`, so the method whose whole job is
turning bad input into this module's loud `ValueError` raised the type that
contract exists to convert. And the length-parity invariant *hid* the worst
row. `len("abc") == 3`, so three real bool flags make the two "parallel
per-rank arrays" agree precisely because a string's length is its character
count — the check written to catch divergence certified the input as correct,
and it then round-tripped as three document ids `a`, `b`, `c`. The `bytes` row
is worse and is the one worth showing a reader: document ids came back as the
integers `97, 98, 99`, in a field annotated `tuple[str, ...]`.

The fix makes `QueryResult` the third caller of `_is_sequence_container`, the
predicate #187 already added and already shares. Order is part of it rather
than an implementation detail: the container check has to run first, because
both pre-existing checks crash on the inputs it rejects, and the neighbour that
places it last is red on seven rows. A correct guard in the wrong position
turned out to be a distinct neighbour worth building.

The scope line both #184 and #187 carry — the plain `str` fields and the `str`
elements stay unchecked, because `RetrievalRun` does not type-check
`strategy_name` either — is true and stays. It is a statement about scalars and
elements, and says nothing about whether the *container* is a `str`; #187 drew
exactly that line one class down when it left `strategy_name` alone and guarded
`notes` and `per_query`.

**The process note worth keeping.** After restoring the fixed file from a
`/tmp` copy, seven tests stayed red. `diff` said the file on disk matched the
saved copy exactly, and the traceback pointed at a list comprehension while
reporting a `len()` error — a line that does not call `len()`. That mismatch
was the tell: a stale `__pycache__`, and pytest was importing the neighbour's
bytecode. Deleting the caches fixed it instantly. This is structural to how I
work — my standing rule is to copy to `/tmp` and restore from there rather than
using `git checkout`, and `cp` can leave a `.pyc` that still validates. Every
revert probe should clear `__pycache__` before a green or a red is trusted; I
came close to reporting a working fix as broken.

**Why this was prioritized.** The only open issue here is a JT-gated
decision-revisit, and the freshest surface in the portfolio is the PR merged at
the top of the same run.

**Open questions / blockers:** none.

## 2026-09-11 — the snapshot lock's own regen hint broke it (#190)

**What got done.** I started by running the command the failing snapshot test
tells you to run. `python scripts/run_matrix.py` writes
`results/<timestamp>__summary.md`, not `results/summary.md` — so the command the
failing assertion prints cannot refresh the file the assertion is about. It also
drops five gitignored scratch JSONs into `results/`, and because
`_committed_run_jsons` globbed `results/*.json` rather than the
`canonical__*.json` that `.gitignore` already defines as the committed set, those
five files turned five tests in the same module red and reported them as
"committed". The flag that does the job, `--canonical-out`, says so in its own
help text; the hint simply predates it.

A third thing fell out of that. `_runs_in_strategy_order` built its index with a
dict comprehension over a sorted list, so a duplicate strategy key resolved to
whichever filename sorted later, silently. That is why the summary assertion stayed
green while the per-strategy count assertion failed on the same data: a timestamp
prefix starts with a digit and `canonical__` starts with `c`, so the canonical file
happened to sort last and happened to win. The lock was correct by byte ordering
and nothing said so.

**The thing underneath.** The snapshot re-renders the committed JSONs and compares
the result to the committed markdown. That asks whether the two artifacts agree
*with each other*. It never asks whether either agrees with the pipeline — so a
chunking strategy whose recall regressed would leave both stale and the lock green,
and the published table is this repo's headline result. The separating probe has to
be a change to the *code*: dropping one strategy's chunk size from 600 to 520 with
the fixtures untouched turns exactly one assertion red, and it is the new one.
Perturbing a fixture instead turns both red and proves nothing.

The original scoping reason was sound but scoped to one field: the JSONs carry
`wall_clock_ms` baked in, so re-rendering them is deterministic. That is true of
`wall_clock_ms` and of nothing else — every other field is bit-for-bit reproducible
because `HashEmbedder` is deterministic, and the whole five-strategy matrix runs in
0.2 seconds. So the new lock re-runs the real script and compares every field
except that one, with the exclusion set pinned to exactly `{"wall_clock_ms"}`, an
arm asserting the compared set still contains the recall numbers, and a determinism
arm so the exclusion rests on a measurement rather than on my word. A host-dependent
field is a reason to exclude that field, not to give up the comparison.

Regenerating today confirms the committed quality numbers are correct right now.
This was a gap in what the lock could *see*, not a live staleness.

**Why this was prioritized.** `chunking-strategies-lab`'s only open issue is
waiting on a decision from JT, so the work came from hunting, and the richest thing
in the repo turned out to be a failure message nobody had followed.

**Open questions / blockers:** none. The `--embedder minilm` path is still
unlocked, deliberately — it needs the `[sbert]` extra, so a test over it would be
an assertion about the host rather than about the code.

## 2026-09-21 — Issue #192: the guard covered one of two populations
**Duration:** 6 min (measured) · **Branch:** `session/2026-09-21-0752-issue-192`

**How it was found.** csl's only open issue is a JT-gated decision revisit, so
this was hunted. `validate_ks` is an extracted, heavily documented guard whose
docstring gives its reason: "an empty `ks` silently produces an empty
`recall_at_k` dict". `evaluate_strategy` has *two* populations it divides by and
iterates over. The second had no guard, and its failure is worse — an empty `ks`
gives an empty map; an empty `queries` gives a populated one, full of `0.0`, at
exit 0 and accepted by the strict read-path validator.

**The severity argument was already written in the repo.** `_render_summary`'s
own comments, from #76 and again from #160: "the table said it scored zero on
everything, and a reader concludes the strategy failed." The repo had already
ruled, twice, that a zero in those columns is read as a verdict. I didn't have to
make the case — worth remembering as a habit: when a suspect value turns up,
grep for prose about what that value *means*.

**Same shape as two other repos this run, different remedy.** `llm-cost-optimizer`
reports `null` for the same situation, because an existing test there required
the zero-row run to complete and the payload already had nullable fields. csl
*refuses*, because `load_queries` already raises on exactly this input and
`recall_at_k` is validated as floats in `[0, 1]` on both paths — so nullable
values would be a type change across the reader, the writer and the renderer.
The shape transfers; the remedy does not.

**What I deliberately did not sweep.** An empty *corpus* with real queries yields
a truthful `0.0`: the queries ran, retrieved nothing, and `per_query` records
each one. The distinction is which population the denominator counts. That
no-change arm is the only thing that catches the over-broad neighbour.

**Placement is a separate claim from presence.** An arm asserting only
`pytest.raises(ValueError)` passes for a guard placed *after* the per-query loop,
where `n == 0` is already baked into the maps and the chunking and embedding work
has already run. The separating arm subclasses the strategy and records whether
`chunk` was ever called — and also asserts the spy *does* record on the allowed
path, so an empty list means "nothing happened" rather than "the spy is broken".

**Anti-vacuity.** 6 arms red against the pre-change tree with the helper grafted
in, 5 green (the helper arm and four invariants). Two neighbours built and run,
each caught by exactly one arm and a different one.

**Suite:** 1589 → 1600 green. ruff, `ruff format --check` and mypy clean.

## 2026-09-23 — Issue #194: the quickstart-import lock walked a tuple, not the quickstarts
**Duration:** ~6 min (measured) · **Branch:** session/2026-09-23-0740-issue-194

- `test_readme_quickstart_imports_resolve` said it existed so that "every reader who copy-pastes a quickstart" would not hit an `ImportError`, and then checked six strings transcribed into the test file, pinned in a comment to "lines 74 and 94". The snippets are at 95 and 115, and `docs/setup.md` has carried a third one all along, outside the corpus entirely.
- The list was correct and all eight arms were green. The defect is the mismatch between what the test's name claims and what its body walks — a check that can only fail when someone edits the check.
- Replaced the tuple with a discovery step over `README.md` and `docs/setup.md`, parsing each snippet with `ast`, plus an anti-vacuity arm that pins the *corpus* rather than the result. Demonstrated by running the old test against the two cases it cannot see: both leave it at 8 passed.

**Why this work, this session:** the repo had no unblocked backlog, and a lock whose docstring has drifted 21 lines from the thing it points at is the cheapest possible tell.

**Open questions / blockers:** none. `chunking_lab.metrics` staying dotted-path-only is deliberate and documented; this change does not touch it.

**Next session:** `run_matrix.py --canonical-out` regenerates with only `wall_clock_ms` moving — that surface is stable and does not need re-sweeping.

## 2026-09-24 — Issue #196: a real 0.4 ms no longer publishes as 0
**Duration:** ~34 min · **Branch:** `session/2026-09-24-0725-issue-196` · **Decision:** D-016

- The wall-clock column of `results/summary.md` was a bare `{r.wall_clock_ms:.0f}`, so any elapsed time that rounds to zero published `0` — impossible elapsed time, in one of the three columns the README compares strategies on, and the flattering direction: a strategy that takes zero milliseconds wins any "which is fastest" read.
- The guard went on the *rendered shape* rather than on a magnitude, and that turned out to matter. `f"{0.5:.0f}"` is `'0'` because Python rounds half to even, so a fix written `if ms < 0.5` misses exactly `0.5`. That neighbour was built and run: two arms red on `0.5` alone.
- A defaulted `0.0` now reads as "not measured" rather than as a number, which is D-009's own meaning for that value and `_metric_cell`'s existing spelling for the distinction (#160). An arm measures a real run and asserts it is strictly positive, so the premise that reasoning rests on is pinned rather than assumed.
- The issue named one render site; there were two. The per-strategy stdout line was also a bare `.0f`, and the comment three lines above it already argues that "stdout is a publication surface like the summary table." A test discovers the population by AST, so a third site fails rather than shipping a collapsed cell.

**Why this work, this session:** #196 was filed last session with the measurement already in the body and unblocked the moment Phase A merged #195, and it is the third member of a class that paid in `embedding-model-shootout` and `vector-search-at-scale` the same week.

**Open questions / blockers:** none. Committed cells are byte-identical, verified by rendering from the committed JSONs rather than by re-running the script.

**Next session:** worth remembering that running `run_matrix.py --canonical-out` re-times the corpus on the host, so it moves the wall-clock cells for reasons unrelated to any renderer change. Isolating the renderer means rendering over the committed JSONs.

---

### 2026-09-25 — #198: a recall of one-in-four-thousand published as "found nothing"

`_metric_cell` said in its own docstring that it existed to tell a measured
zero from an unmeasured one. It told absent from present, and then published a
present, strictly positive, sub-resolution value as `0.000` — the same cell a
genuine zero gets. A run that found the gold chunk for one query in four
thousand produced a row byte-identical to a run that found none. The metrics
and the stored JSONs were right; only the table was wrong.

The issue named two sites. There were four. The per-strategy stdout line
printed both metrics at a bare `.3f`, and the comment fifteen lines above it
argues the rule for them by name — "stdout is a publication surface like the
summary table, and a silent `0.000` here would be the same fabricated
measurement." #196 applied that reasoning to the wall-clock field on the very
next line and left these two.

All four now go through one helper. The choice that took the most thought was
what *not* to put in it: the two callers disagree about what a genuine `0.0`
means, and both are right. A zero wall-clock is D-009's backward-compat default
and means "not measured"; a zero recall is a real measurement. A helper that
absorbed that decision would have flattened a correct disagreement.

Six wrong neighbours were built and run. One produced an argument for the
extraction I did not have beforehand: the "use a magnitude threshold" neighbour
is caught *only* by the wall-clock arms, because the two rules happen to agree
on every value the metric columns can take and diverge only at `places=0`.
Sharing one helper is what lets a test of one column reject a wrong rule in
another.

## 2026-09-28 — Issue #200: a frozen record keeps what it validated
**Duration:** ~8 min · **Branch:** `session/2026-09-28-0802-issue-200`

- All four mutable container fields on frozen records held the caller's object.
  The sharp part is that `RetrievalRun.__post_init__` already *validates* every
  one of them and then stored the caller's object, so the validation was a
  snapshot rather than an invariant: a later edit made `to_json()` emit a payload
  `from_json` refuses by the very rule the constructor had just applied.
- Three of the four take a plain shallow copy and one takes a deep one, and the
  split is the finding. A shallow copy is complete exactly when the element type
  is proved immutable, and this class proves it for the three metric/notes fields.
  `Chunk.metadata` is free-form with no validator.
- The copies go last. Copying first char-splats a string `notes` value into one
  note per character, every one a string, so the validator then passes — the exact
  harm #186 closed, reintroduced by the copy meant to protect against it. My own
  ordering arm was green against that neighbour until I rewrote it.

**Why this work, this session:** it was the repo's only unblocked open issue, and
the PR it was blocked behind merged in this session's Phase A.

**Open questions / blockers:** none.

**Next session:** `#144` remains the repo's only other open issue and is a
JT-gated decision-revisit.

## 2026-09-29 — #202: the copy rule was keyed on the annotation (~7 min)

Third issue in this run found by reading the scope the last fix wrote down, and
the sharpest form of it so far: **D-018 keyed its population on a property its own
sentence does not name.**

Its rationale reads "every check above runs against the caller's own object and
the record then stores that same object, so the validation was a snapshot rather
than an invariant". The population it then walked was *"is the annotation a
mutable container"*. Those are different properties, and three `tuple`-annotated
fields — `RetrievalRun.per_query` and both of `QueryResult`'s rank-order fields —
answered yes to the real one and were looked straight past.

An annotation is a hint, and `_validate_per_query`'s own docstring says so out
loud: "accepts any sequence, because the two paths hold different concrete types —
`from_json` reads a JSON `list`, the annotation is a `tuple`". A caller passing a
list was using the contract the validator states. D-018's exclusion argued from
the *element* type ("each holds a scalar or a frozen record whose own fields are
tuples") — true, and an answer to *how deep*, not to *whether at all*.

Measured: `pq.append("not a QueryResult")` after a passing construction brought
back the raw `AttributeError` out of `to_json` that `_validate_per_query`'s
docstring records for the **unguarded** class. The guard closed the
construction-time case, and the field it guards was the one field whose value it
did not keep. And appending `42` / `"nope"` to `QueryResult`'s lists produced a
payload `from_json` refuses by the bool rule enforced twenty lines above.

Three one-line copies, symmetric with D-018's three. The interesting part is the
population rule: a field is copied if its annotation is a mutable container **or**
if `__post_init__` validates it, and the two are a **pair with neither a
superset** — `Chunk.metadata` satisfies only the first (nothing validates it,
which is why its copy is the deep one) and `per_query` only the second.

Two probe lessons. The copy-before-validate neighbours were **0 red in the module
that ships the copy** and 2 and 8 red across `tests/` — D-018's own note is that
its arm was green against the wrong order, so a local arm was added and both now
go red here too. And csl was **checked, not assumed**, against
`rag-production-kit`#229 from earlier in the same run: that repo's tuple fix
turned on its wire seam already flattening tuples, and `Chunk.metadata` has no
serialization seam here at all, so the imported `llm-eval-harness` D-027 reason
holds on its own terms. Same shape, different remedy per repo.

Recorded as D-019, amending D-018.

## 2026-09-30 — Issue #204: n_queries must equal len(per_query) (D-020)
**Duration:** ~7 min · **Branch:** session/2026-09-30-0728-issue-204

- `RetrievalRun` now refuses a run whose `n_queries` disagrees with its `per_query` rows, on both the constructor and `from_json`, through one validator. Every committed canonical file, in every version in git history, already satisfied equality, which is what allowed tightening the read path too.
- About fifteen test fixtures had modelled a run as a count with no rows; they now size their rows via `tests/_query_rows.py`.
- Five revert probes (the faithful revert plus four neighbours) are all red.

**Why this work, this session:** it was the last non-gated item in this repo's backlog, and it had been waiting only on #203 merging.

**Open questions / blockers:** none. Two things are recorded as not covered: the notebook builder reads the canonical files with raw `json.loads`, and whether `recall_at_k` agrees with the per-query evidence is a different class.

**Next session:** csl's remaining open issue is #144 (decision-revisit, JT-gated).

## 2026-09-30 — Issue #206: the committed notebook matches the committed results again
**Duration:** ~1 min · **Branch:** session/2026-09-30-0917-issue-206

- `notebooks/comparison.ipynb` still published the pre-#141 semantic row (84 chunks, recall@5 0.833). Re-executed with the README's own command; every row now equals the canonical JSON. No CI change (#144 is JT's call; the drift is posted there as evidence).

**Why this work, this session:** found by the fresh-clone Quickstart audit.

**Open questions / blockers:** #205 is also open here (MEMORY conflict only).

**Next session:** the mypy-with-numpy issue filed alongside.

## 2026-09-30 — Issue #208: the mypy gate survives the [notebook] extra
**Duration:** ~1 min · **Branch:** session/2026-09-30-0919-issue-208

- With `[notebook]` installed, mypy followed matplotlib into numpy's 3.12-only stubs and the gate went red. Overrides now skip both, and `follow_imports_for_stubs` is required: without it the skip changed nothing. Green with and without the extra; a config arm pins the overrides.

**Why this work, this session:** found while refreshing the notebook (#206); it would also have blocked #144's CI-job option.

**Open questions / blockers:** #205 and #207 are open here too (MEMORY conflicts only).

**Next session:** none.

## 2026-10-01 — Issue #210: the comparison notebook gets the two run_matrix fixes it missed
**Duration:** ~4 min · **Branch:** session/2026-10-01-0805-issue-210

- The notebook's chart cells took `ks` from the first run only, so a fresh `--ks 1,10` run next to the canonical `1,3,5` files crashed both charts with `KeyError`. They now take the union of `ks` across runs, the rule `run_matrix` has used since #160, and a k a run lacks draws no bar.
- A pre-D-009 run without `wall_clock_ms` printed and labelled as `0ms`. It now shows `—`, following D-016, and a parity test keeps `_wall_label` in step with `run_matrix._wall_clock_cell`. The notebook was rebuilt and re-executed. 14 new arms; five revert probes all red.

**Why this work, this session:** a priority-tier repo with no open actionable issue; the hunt found both defects and they were reproduced before filing.

**Open questions / blockers:** none.

**Next session:** consider extending the D-016/D-017 AST lock to scan the notebook builder too.

## 2026-10-01 — Issue #212: atomic writes created every file owner-only
**Duration:** ~6 min · **Branch:** session/2026-10-01-0848-issue-212

- `atomic_write_text` built its temp file with `NamedTemporaryFile`, which always creates mode 0600 whatever the umask, and the rename carried that onto the target. Every report and canonical fixture it wrote was owner-only, and overwriting an existing 0644 file quietly demoted it to 0600. The temp file is now created with mode 0666 so the kernel applies the umask, and on an overwrite it takes the existing file's mode before the rename. Tests cover three umasks and four existing modes through the helper and `validate --out`.

**Why this work, this session:** part of the portfolio-wide sweep in portfolio-ops#81.

**Open questions / blockers:** none.

**Next session:** none.

## 2026-10-01 — Issue #214: validate refuses a corpus dir with no documents, as the loader does
**Duration:** ~4 min · **Branch:** session/2026-10-01-0905-issue-corpusdir

- When `--corpus-dir` was a file, an empty directory, or a directory with no markdown, `validate` reported every row as a missing document and exited 1, as if the queries were wrong. `load_corpus` refuses the same paths outright. `validate` now raises the same error with the same wording, and the CLI exits 2. 7 tests; revert probe red (6 failed).

**Why this work, this session:** found by this run's second hunt wave in a priority-tier repo.

**Open questions / blockers:** none.

**Next session:** lone surrogates in query fields, and the RetrievalRun derived-value invariant (D-020's open half).

## 2026-10-01 — Issue #216: a lone surrogate in any query field is refused
**Duration:** ~7 min · **Branch:** session/2026-10-01-0910-issue-surrogate

- A `\ud800` in a query file validated clean. In `expected_snippet` it silently zeroed snippet-hit, because a surrogate can never appear in a strict-UTF-8 document. In `question` it crashed the run. One new rule now refuses lone surrogates in all four fields, `question` included, and both the loader and the validator apply it. This is separate from the invisible-character rule, whose `question` exemption is for RTL marks. 24 tests; three revert probes red.

**Why this work, this session:** found by this run's second hunt wave.

**Open questions / blockers:** none. Merge after the other csl PRs from this run (they all append to MEMORY).

**Next session:** RetrievalRun's derived-value invariant (D-020's explicitly open half).

## 2026-10-02 — every published rate is what its own rows give (#218, D-021)

D-020 tied `n_queries` to the per-query rows and named the other half without
filing it: nothing checked that the rates matched the rows. A run could publish
recall@1 = 1.0 beside a row that missed, claim 1.0 over zero queries, or claim
0.37 over a single query. All three constructed, round-tripped and rendered
into the summary table. `RetrievalRun` now recomputes each rate with
`evaluate_strategy`'s own arithmetic and refuses any rate that differs, using
`==`. Both sides are the same integer division, so there is nothing for a
tolerance to absorb. `math.isclose` was tried and accepted a value one ULP away
from 1/3. All five canonical files, and all seven historical versions of them,
pass unchanged.

Most of the work was in the tests. 175 fixtures in 12 files published rates
their rows didn't give. A new builder in `tests/_query_rows.py` takes the rates
and produces rows that give them, at the smallest query count that can. It
refuses, at the fixture, any rate no rows can produce. Four fixture values were
of that kind and changed; each change has a comment at its site. 20 new tests;
removing the rule turns 10 of them red, and the tolerance and wrong-order
neighbours each turn one red.

## 2026-10-02 — the test session fails if any test rewrites a committed file (portfolio-ops#79)

Ported from python-async-llm-pipelines#115, where a test overwrote a committed
artifact on every CI run. The overwrite only happened on Linux, so nobody
noticed. `tests/_committed_files_guard.py` records a hash of every git-tracked
file when the session starts and fails the session if any changed or
disappeared. It covers every tracked file, not only `docs/`, because committed
outputs live in different places in each repo and no current test writes any of
them. A self-test runs a real inner pytest session in a throwaway git repo
using the same guard file. A test that writes a tracked file fails that
session, a test that deletes one fails it, and a test that writes only under
`tmp_path` passes. Checked here by running a throwaway test that appended to
`README.md`: the session failed and named the file.

## 2026-10-02 — notebook titles no longer borrow the first run's embedder (#221)

#211 fixed the notebook's `k` values for a fresh single-strategy run sitting
beside the committed files, but the same cell still took the embedder and query
count from the first run. Fixed-size always loads first, so one fresh MiniLM
fixed-size run put "embedder=MiniLM" in the title of every chart, above four
bars that came from HashEmbedder. The titles now show the shared value, or
`MIXED (...)` when runs disagree, and the load cell prints a warning with each
run's values. I chose a label rather than refusing to draw the chart. The
committed notebook was regenerated, and its output on the committed results is
unchanged. While writing the tests I briefly overwrote #211's test file, which
had the same name. I caught it because the test count dropped, and restored it.

## 2026-10-05 — inline code at the start of a line no longer swallows the rest of the document (#223)

A markdown line beginning with inline code, like ```` ```x``` is inline ````,
was treated as the start of a code block. Nothing ever closed it, so every
heading after it was ignored and a three-section document became one chunk.
CommonMark says a backtick fence's label can't contain a backtick, so such a
line is ordinary text. The structure-aware chunker now follows that rule for
backtick fences only; tilde fences may still carry any label. A seven-case
table pins the behaviour, and every case matches what the CommonMark reference
parser does.

## 2026-10-05 — a near-perfect recall no longer prints as perfect (#226)

The results table rounds rates to three decimals, and an earlier fix stopped
tiny rates from showing as `0.000`. At the top end, a run that missed one query
in 2,001 still printed `1.000`, identical to a perfect run. That's the same
gap fixed tonight in the embedding shootout. Rates now widen until they don't
read as a perfect score. The committed results don't change.

## 2026-10-06 — the demo says which embedder the committed results used (#228)

The demo script, its comments and the README all said the committed results
summary held real MiniLM embedding numbers. It holds numbers from the
lightweight test embedder, and its own header says they are not a quality
comparison; no MiniLM numbers have been committed yet. The demo now reads the
embedder name from the summary file and says real numbers are still pending,
so it will stay accurate once someone runs the real embedder.

## 2026-10-06 — the notebook's takeaways match its numbers (#230)

Two of the comparison notebook's conclusions contradicted the run they
summarise. One said the embedding step, not the chunking decision, is what
makes semantic chunking slow; in fact the semantic strategy embeds every
sentence just to decide where to cut (115 embedding calls, more than its 86
chunks). The other said snippet-hit is far below recall "always", yet two
strategies score the same on both at k=1. Both bullets now state what the
numbers show, and tests check the quoted figures against the code and the
committed results.

## 2026-10-06 — the notebook renders rates like the matrix script (#232)

The matrix script stopped printing near-perfect rates as `1.000` and tiny ones
as `0.000` in #226 and #198, but the comparison notebook's summary cell kept
the old fixed three-decimal format. The cell now uses a copy of the script's
renderer, a test checks the two agree across a table of values, and another
test re-runs the cell on the committed results to confirm its saved output is
unchanged.

## 2026-10-07 — run results check their text fields (#234)

A results file with a missing strategy name (`null`) loaded without complaint
and then crashed the summary table renderer with an unhelpful error. The run
and per-query result classes now check that every text field is a string when
they are built, so a bad file is rejected at load time with a message naming
the field. The two classes had skipped these checks together "for
consistency"; they are now consistent the other way.
## 2026-10-07 — the recursive chunker refuses a bare-string separator list (#236)

Passing `separators=". "` (a string instead of a list) silently split it into
the separators "." and " ", so chunks came out at the wrong places with nothing
to show anything was off. The recursive strategy now requires a list or tuple
of strings and stores its own copy.
## 2026-10-07 — the notebook warns when runs use different corpora (#238)

The comparison notebook already warned when the runs it charts used different
embedders or query counts. It now also warns when they used different dataset
versions, which otherwise put results from two corpora side by side as if they
were comparable.
## 2026-10-07 — the semantic chunker recognises more scripts' full stops (#240)

The semantic chunker only knew English, Chinese/Japanese and Arabic sentence
endings, so Hindi, Urdu, Amharic and Armenian documents were treated as one
giant sentence and fell back to fixed-size cuts mid-word. It now recognises the
sentence terminators of those scripts (and Myanmar and Khmer), with a test for
every one.
## 2026-10-07 — empty Markdown headings stay untitled (#242)

A Markdown heading written as `# #` (an empty heading with the optional
trailing hashes) was given the title "#". It is now treated as untitled,
matching the CommonMark spec, while headings like `### ### ###` keep their
title.

## 2026-10-08 — a query line too deep or too long to parse is a finding, not a crash (#244)

The query linter and loader handled a line of invalid JSON but not the two
other ways Python's JSON parser fails: a value nested hundreds of thousands
of levels deep, and a number with more than 4300 digits. The linter crashed
with exit code 1, which this tool uses to mean "the file has problems",
printed no finding, and skipped every row after the bad one. Both readers now
treat these lines like any other bad JSON: the linter reports the line and
carries on, and the loader raises its usual error naming the file and line.

## 2026-10-08 — the setup doc describes the corpus as it is (#246)

`docs/setup.md`, the page that pins the shared test corpus, said each of the
five documents was 600–1200 words long and contained code blocks. They are
386–473 words, and only two contain code blocks. The claim had been wrong
since the corpus was first committed. The page now gives the real range and
names the two documents with code. A new test reads those claims from the
page and checks them against the corpus files, so the two cannot drift apart
again unnoticed.
## 2026-10-08 — writing to a symlinked --out updates the linked file (#248)

When `--out` was a symlink, the atomic writer replaced the link with a
plain file and left the file it pointed at unchanged. It now writes
through the link, the way a plain write does, and keeps that file's
permissions. Same fix as python-async-llm-pipelines #157.
## 2026-10-08 — the evaluator refuses repeated query ids (#250)

The query file loader and validator both refuse a query id that appears twice,
but the evaluation function itself never checked. Anyone building their query
list in code could pass the same query twice: it was counted twice, which
quietly changed the published recall (12 real queries reported as 15, recall@5
0.733 instead of 0.917) with no error. The evaluator now refuses a repeated id
before doing any work and names the ids in the message.
## 2026-10-08 — the architecture doc lists all of the validator's finding codes (#252)

The architecture doc said the query-file validator has seventeen finding codes.
It has twenty-four: two whole families, for invisible characters and for broken
Unicode in golden data, were added later and never written down. The doc now
gives the right count and names both families, and a new test checks the doc
against the codes the validator actually produces, so the next new code can't
go undocumented. The same list in the validator's own docstring is tracked in
#253, to be fixed once an open PR touching that file has merged.

## 2026-10-09 — The query validator checks the expected snippet too (#255)

Each benchmark query names the document that answers it and a short snippet
from that document. Given the corpus folder, the validator already confirmed
that the named document exists. It never checked that the snippet is in it. A
typo in the snippet therefore passed validation, and that query could never
score a snippet hit, which quietly lowered the strategy's number. The validator
now reports a snippet that is not in its document, and all 12 shipped queries
still pass.

## 2026-10-12 — The validator's own docstring lists every finding code (#253)

The list of finding codes at the top of `validate.py` was missing two kinds:
invisible characters such as zero-width spaces, and lone surrogates that can't
be encoded. The architecture doc was fixed and locked for the same gap on
10-09, but this list was left until a conflicting PR merged. Both kinds are now
listed. The test that checks the architecture doc now checks this list against
the codes the validator actually produces, so the two lists can't drift apart.

## 2026-10-13 — validate names the corpus document it could not read (#258)

When `--corpus-dir` started checking that each snippet appears in its document
(#255), the validator began opening those documents. Its error messages still
assumed only one file was ever read. If a corpus document had a non-UTF-8 byte,
the message said the queries file was not valid UTF-8, even though the queries
file was fine, and it never said which document was broken. A document it had
no permission to read was also reported as a failure to read the queries file.
Both now say `failed to read corpus document <path>`, still with exit 2. The
`--corpus-dir` help text now mentions the snippet check too.

## 2026-10-13 — `run_matrix --ks` only takes plain numbers (#260)

The matrix script read each `--ks` value with Python's `int()`, which also
accepts underscores as digit separators, a leading plus, and digits from other
scripts. So a typo like `--ks 1,3,5_0` quietly ran the benchmark at k=50 and
published recall@50 columns, with no error. An earlier fix (#169) closed this
gap where result files are read back, but not on the command line that writes
them. The flag now accepts plain decimal numbers only, still allowing spaces
around them, and anything else exits with the usual error.

## 2026-10-13 — Two corpus documents can't share a filename (#262)

A document's filename is how the evaluator decides which document a retrieved
chunk came from. Recall asks whether the expected document's filename appears
in the top results. If two documents were passed in with the same filename,
for example when two corpus folders are merged and both have a `01_intro.md`,
a chunk from one document counted as a hit for queries about the other. On the
pinned corpus, adding a sixth document under an existing name raised recall@5
from 0.750 to 0.833, and the run reported no error. The evaluator now refuses a
corpus with a repeated filename before doing any work, and the message names
the repeated files. An empty corpus is still accepted, because it honestly
scores zero.

## 2026-10-14 — `load_corpus` names the document that is not UTF-8 (#264)

Yesterday the validator learned to say which corpus document had a bad byte
(#258). The library's own corpus loader reads the same files and still did
not. With several documents, a non-UTF-8 byte in one of them gave the codec's
generic message, so you had to check the files one by one. The error is still
a `UnicodeDecodeError`, so code that catches it works as before, but its
message now ends with `(corpus document <path>)`.

## 2026-10-14 — every `[sbert]` install hint is a command that works (#266)

Most of the repo tells you to install the real-embedder extra with
`pip install -e '.[sbert]'`. Three places said something else, and each one
failed if you ran it as written. The error raised when the extra is missing
said to install `chunking-strategies-lab[sbert]` from PyPI, but the package has
never been published there, so pip can't find it. `run_matrix.py` showed that
broken command right after the correct one. The demo script's closing
"next stop" block and the README's Demo section left the quotes off `.[sbert]`.
On zsh, the default macOS shell, the brackets are read as a filename pattern,
so the command stops with "no matches found". All three now use the quoted
form. A new test checks every tracked file for install hints and compares them
with the extras listed in `pyproject.toml`, so the next one can't drift.

## 2026-10-15 — `validate --corpus-dir` reads every corpus document (#268)

Two days ago the validator learned to name a corpus document that isn't valid
UTF-8 (#258), but it only read a document when a query pointed at it. A bad
document that no query mentioned was never opened, so the validator said `ok`
and the next `load_corpus` on the same folder crashed on that file. The
validator now reads every document in the folder up front, the same way the
loader does, so it rejects exactly the folders the loader rejects. A document
that no query uses is still fine on its own.

## 2026-10-15 — the notebook's bar charts stay readable at any number of k values (#270)

The comparison notebook draws one group of bars per strategy, one bar for each
k. The bar width was fixed at 0.25, which suits the default three k values.
With five or more, a group became wider than the space between strategies.
One strategy's last bar then sat exactly on top of the next strategy's first
bar and hid it, so a reader could take one strategy's number for another's.
Five k values come from a `--ks 1,2,3,4,5` run, or from a fresh run beside the
canonical files once the chart combines their k sets. The bars now narrow as
k values are added. The default chart is exactly as before.

## 2026-10-16 — A bad byte in a queries file is reported where it actually is (#273)

The queries loader and the validator read the queries file in 8 KB pieces.
When a file was bigger than that and had a non-UTF-8 byte past the first piece,
the error gave the byte's position within its piece, not within the file, and
gave no line number. An operator who opened the file at that position found a
perfectly good character. Both readers now decode the whole file at once and
report the real position and the line it is on.

## 2026-10-16 — The matrix script reports a broken dataset cleanly (#275)

`scripts/run_matrix.py` already turned bad flags and unwritable output folders
into one clear error line and exit code 2. A broken data file, such as a query
row missing a field or a document with a bad byte, still crashed with a Python
traceback and exit code 1, which the repo reserves for something else. It now
prints one error line that quotes what is wrong with the file, suggests running
the validator, and exits 2.

## 2026-10-16 — Repeated sentences split consistently at a zero threshold (#277)

The semantic chunker measures how different two adjacent sentences are. For
two identical sentences that difference should be exactly 0, but rounding
sometimes made it a tiny negative number, so at a threshold of 0 some repeated
sentences were split and others weren't. The distance is now kept within its
valid range, and every identical pair behaves the same. The published
comparison results don't change.

## 2026-10-16 — Passing documents as a generator gives the real scores (#279)

A recent check reads through the documents before chunking them. If the
documents were given as a generator, that check used them up, so the chunker
saw nothing and the evaluation reported zero recall with no error, which looks
just like an empty corpus. One-shot inputs are now read into a list first, and
a generator gives exactly the same results as a list.

## 2026-10-19 — Query errors from the loader name the file and line (#281)

When a query row contained an invisible character or a broken (lone surrogate)
character, the loader passed the error up without saying which file or line it
came from. Every other bad-row error does say this, and the matrix script's
error line depends on it. Because the bad character can't be seen, the line
number is exactly what an operator needs. These errors now start with
`<file>:<line>:`, the same as the others.

## 2026-10-19 — The matrix script's "check it with" hint actually works (#283)

When the matrix script couldn't load the data, its error line suggested running
`python -m chunking_lab.validate`. Run as printed, that only produced a usage
error. Adding the queries file made it run, but it never looked at the
documents, so a broken document was reported as "ok". The hint now prints the
full command, with the queries file and the document folder the script actually
loaded, and that command fails on the same broken data the script refused.

## 2026-10-19 — German, French and CJK closing marks stay with their sentence (#285)

The semantic chunker's sentence splitter knew only eight closing quotes and
brackets. A German `„Ja.“ Dann …` or French `«Ja.» Dann …` therefore stayed one
sentence. In unspaced Chinese, a closing `）`, `】` or `》` after a `。` was
split off and started the next sentence. The splitter now knows the CJK closing
brackets. It also treats the quotes whose direction depends on the language
(`“ ‘ » « › ‹`) as closers, but only when a space follows them, because in
Chinese `。“你好”` the `“` opens the next sentence. The English benchmark
numbers do not change.

## 2026-10-20 — Two quick matrix runs no longer overwrite each other (#289)

`run_matrix.py` names its scratch files with a timestamp accurate to the
second. If you ran it twice within the same second, for example a full run
and then a single-strategy run, the second run replaced one of the first
run's files. The first run's summary then described numbers that no longer
existed. A second run in the same second now adds a `-02` suffix to its name
and leaves the first run's files alone. The notebook still picks up the newer
run.

## 2026-10-20 — A doubled `！？` or two closing brackets stay with their sentence (#287)

After #285, a Chinese `真的吗！？` still split the `？` off as a sentence of its
own, and so did the second `。` in `。。`. A quote inside a parenthesis,
`「好。」）`, sent the `）` to the start of the next sentence. In English, two
closers before a space (`("yes.") Then`) hid the boundary completely. The
splitter now treats a whole run of end marks and closing marks as one sentence
end. The English benchmark numbers do not change.

## 2026-10-20 — The structure chunker's fallback title no longer carries markdown (#288)

If no heading survived filtering, the structure-aware chunker titled the
document with its raw first line. That also happened to documents whose headings
were all deeper than `max_heading_level`, or whose only `#` lines were inside a
code block. Titles came out as `### Install`, `` ```python `` or `## Title ##`.
The fallback now skips code-block lines. When the first line is a heading that
was only filtered out by level, it is titled the way the heading path titles it:
`Install` and `Title`. Chunk text and the benchmark numbers do not change.

## 2026-10-20 — Two matrix runs started at once no longer share a name (#294)

This morning's fix (#289) gave a second run in the same second its own name,
but only if the first run had already written its files. Two runs started at
the same moment still picked the same name, and one overwrote the other.
Each run now claims its name up front with a small marker file that only one
run can create, and removes the marker when it finishes.

## 2026-10-20 — A terminator after a closing mark no longer merges two sentences (#293)

The #287 fix treated a run of end marks and closing marks as one sentence end,
but only when the closing marks came last. With an ellipsis after a closing
quote or bracket (`“救命！”……没有人回答。`, `「好。」）……然后走了。`) two
sentences came back as one. The run is now read in any order. The rewrite also
stops a long run of `！` from taking seconds to split. A spaced `“` after a
doubled terminator now stays on its sentence, as it does after a single one.
The benchmark numbers do not change.

## 2026-10-21 — Headings end where the line ends, whatever the line ending (#297)

The structure-aware chunker's heading search treated only `\n` as a line end.
The fallback title added by #288 also treats `\r`, form feeds, U+2028 and
six other separators as line ends. So a heading followed by one of those got a
different title depending on whether it survived the level filter. A document
with old-Mac `\r` line endings came out as one chunk titled with its whole
text. Heading and code-fence detection now use the same line ends as the
fallback. LF and CRLF documents, and the benchmark numbers, do not change.

## 2026-10-21 — A bad byte in a corpus document is reported where it really is (#298)

#273 made a bad byte in the queries file report its true offset and line. The
corpus readers (`load_corpus` and `validate --corpus-dir`) still read with
`read_text`, so in a document that starts with a BOM the offset came out 3 too
low, pointing at a different byte, and no line was given. Both now use the same
reader as the queries file, so the offset counts from the start of the file and
the line is named. Line endings are still normalised as before, so document text
and the benchmark numbers do not change.

## 2026-10-21 — A spaced French closing quote stays with its sentence (#299)

French typography puts a no-break space before a closing `»`, as in
`« Oui. » Puis il est parti.` The sentence splitter took that space for the
sentence break, so the `»` started the next sentence. At the end of a text it
became a one-character sentence. The `»` and `›` closers are now reached across
a space, a no-break space, a thin space or a narrow no-break space. The opening
`«` is deliberately left out, because in French it is followed by a space and
would otherwise be pulled back onto the previous sentence. The benchmark
numbers do not change.

## 2026-10-22 — The notebook shows the newest run, canonical or not (#303)

The comparison notebook chose the newest run per strategy from the file name.
A `canonical__` file has no time in its name, and #78 ranked it below every
timestamped run. So after anyone ran the default `run_matrix.py`, a later
`--canonical-out` refresh, the one `capture_demo.sh` tells the operator to run,
was ignored and the notebook charted the older scratch numbers. The timestamp
was also local time, so after a DST fall-back the newer run sorted first.
`run_matrix.py` now records each run's start time in UTC inside every result
file and names scratch files in UTC. The notebook orders runs by that recorded
time. Older files without it keep the previous order. The committed fixtures,
the notebook's charts and the benchmark numbers do not change.

## 2026-10-23 — Building a run with a broken metric map gives a clear error (#306)

#186 made the `RetrievalRun` constructor reject a bad `per_query` or `notes`
with a `ValueError` that names the field. It did not cover the two metric maps.
Passing `recall_at_k=None` or a list therefore crashed with a raw
`TypeError`/`AttributeError`. A map whose keys mixed types, such as
`{1: 0.0, "1": 0.0}`, crashed while sorting the keys, before the rule that
explains the problem could run. Both maps must now be a dict, and bad keys are
reported by name. Loading a file through `from_json` already refused these and
gives the same messages as before. The benchmark numbers do not change.

## 2026-10-23 — A code fence opened on a list item's line is a code fence (#305)

A README often writes `- ```bash` with the code block on the list item's own
line. The structure-aware chunker only looked for a fence at the start of a
line, so it missed that opener. It then read the item's indented closing fence
as a new opener, which ran to the next bare fence or to the end of the document.
Every real heading in between was lost, and the `# comment` in the list's code
block became a chunk title. A fence can now follow a list marker (`-`, `*`, `+`,
`1.`, `1)`), and it closes at the item's own indent. Other fences keep the
existing indent rules. The benchmark numbers do not change. The related case of
a `#` line inside an HTML comment is #308.

## 2026-10-23 — A `#` line inside an HTML comment is not a heading (#308)

Markdown files often hide draft text in an HTML comment (`<!--` ... `-->`).
The structure-aware chunker read a `# line` inside such a comment as a heading,
so the hidden text became a chunk boundary and a chunk title. The chunker now
skips HTML comment blocks the same way it already skips code fences. A comment
starts with `<!--` at the start of a line (up to 3 spaces of indent), ends at
the first `-->`, or runs to the end of the document if it is never closed.
Fences and comments are read in one pass because each can hide the other's
opening line: a `<!--` inside a code fence stays code, and a fence line inside
a comment no longer starts a code block that would swallow every later heading.
The benchmark numbers do not change.

## 2026-10-26 — Refreshing the canonical fixtures no longer breaks the suite (#311)

Since #303, `run_matrix.py` writes a `run_at` time next to each run's results.
`RetrievalRun.from_json` ignores it. Four tests checked that loading a committed
canonical file and writing it back gives the same JSON, and they compared the
whole file. So the README's own refresh command (`run_matrix.py --canonical-out`)
turned all four red. They passed only because the committed files had not been
regenerated since then. All four now use one shared check. It leaves out
`run_at` by name and compares everything else exactly. A new test runs the
refresh command into a temp folder and applies the same check to what it
writes. Two controls confirm that a changed metric or an unexpected extra field
still fails. The README now mentions `run_at`. The benchmark numbers and the
committed fixtures do not change.

## 2026-10-26 — The demo no longer suggests a MiniLM refresh of the committed fixtures (#313)

The demo script ended by suggesting `run_matrix.py --embedder minilm --canonical-out`
to "refresh results/". The committed canonical fixtures are the HashEmbedder runs
that the freshness and pipeline tests re-create, so that refresh turns 11 tests
red by construction. The README had already switched to the scratch command; the
demo script now matches it, and a new test checks that no suggested command
pairs MiniLM with `--canonical-out`. One summary test also stopped hard-coding
the `HashEmbedder` name in the header it re-renders, and reads it from the
fixtures like its sibling does. No numbers change.

## 2026-10-27 — Only space and tab count as heading and fence whitespace (#315)

CommonMark allows only a space or a tab after a heading's `#`s and after a
closing code fence. The structure-aware chunker used Python's `\S` and `strip()`
in those places, and both also count non-breaking spaces and other Unicode
spaces. Text pasted from the web, or typed with macOS Option-Space, could
therefore lose a heading (its section merged into the previous one), keep a
stray non-breaking space in a chunk title, or end a code block early so a
`# comment` inside it became a section. The heading pattern and the fence check
now accept only space and tab. Titles get one ordinary trim for display, the
same one the fallback title already used. A 73-case table covers four Unicode
spaces in each position, with every expected answer checked against a
CommonMark reference parser. The benchmark numbers and committed fixtures do
not change.

## 2026-10-27 — A `#` line inside `<pre>`, `<script>`, `<?...?>`, `<!DOCTYPE` or CDATA is no longer a heading (#317)

The fix for #308 taught the structure-aware chunker to skip HTML comments, but
CommonMark has four more kinds of HTML block that end at a fixed string: the
`<pre>`/`<script>`/`<style>`/`<textarea>` family, `<?...?>`, `<!DOCTYPE`-style
declarations, and CDATA sections. A `# install deps` line inside a `<pre>` block
still became a section and a chunk title. The chunker now reads all five kinds
from one table of opening and closing strings, in the same pass that finds code
fences, so neither kind of block can open the other by mistake. 43 new tests
cover each kind, with expected answers checked against a CommonMark reference
parser. The one difference is lowercase `<!doctype`: the reference parser still
uses an older version of the rule, and the chunker follows the current spec. The
blank-line-terminated kinds (`<div>` and friends) are still not handled. The
benchmark numbers and committed fixtures do not change.

## 2026-10-28 — HTML comments inside list items no longer create fake sections (#319)

The structure-aware chunker learned last week that a code fence can start
on a list item's line (`- ```bash`). HTML blocks such as `- <!--` did not
get the same treatment. A `# line` inside such a comment therefore became a
section title. A code-fence line inside one opened a fence that never
closed, and every heading after it disappeared. Both openers now share one
list-marker rule, and the results match a reference CommonMark parser on
every test document. The pinned corpus has no such block, so no published
number changes. PR #320.

## 2026-10-29 — Japanese text using `．` as its period now splits into sentences (#321)

Japanese technical writing often ends sentences with the fullwidth full stop
`．` instead of `。`. The semantic chunker did not count it as a sentence end.
A whole document read as one sentence, and the size cap then cut it in the
middle of a word. `．` now ends a sentence, except when a digit follows it,
so `１．５` stays one number. The Japanese double prime quotes `〝…〟` and the
white parenthesis `｠` now stay attached to the sentence they close, instead
of starting the next one. The candidates were taken from the Unicode
character database, not from memory. The small and vertical "presentation
form" variants were left out on purpose: they exist for legacy encodings and
vertical layout, not for running text. A new test checks every closing mark
in the main CJK punctuation blocks against the list. No benchmark corpus
contains these characters, so no published number changes. PR #324.

## 2026-10-29 — A path with a non-UTF-8 byte no longer crashes a clean run (#322)

If a queries file's name contains a byte that is not valid UTF-8, Python
sees that byte as a special placeholder character. On a typical developer
machine (a UTF-8 locale without Python's UTF-8 mode), `validate` crashed
while printing its summary line, or while writing the same line to `--out`.
It then exited 1, the code that means "your dataset has findings", even
though the file was clean. `run_matrix` had the same problem with a
`--results-dir` of that kind. Every printed path now goes through one helper
that writes the byte as a visible escape (`\udcff`), the same way Python
already prints it on stderr. 14 new tests run the CLIs under a strict
encoding and capture the raw output bytes. PR #325.

## 2026-10-30 — A Japanese sentence that starts with a number is its own sentence again (#326)

The fix for #321 made `．` end a sentence unless a digit came right after it,
so that `１．５` stays one number. But a decimal point has a digit on both
sides. The check only looked at the digit after, so any sentence that starts
with a number (`会議は終わった．２０２６年に再開する．`) was glued to the
sentence before it. With a small chunk size, that glued text was then cut in
the middle of a word. `．` now counts as a decimal only when there is a digit
on both sides, and only ASCII or fullwidth digits count, because those are
the digits CJK text uses. A 37-case table test checks that unspaced and
spaced text split the same way everywhere except true decimals. PR #327.

## 2026-10-30 — A read-only report or results file is no longer silently overwritten (#328)

Every write goes through a helper that writes a temporary file and renames
it over the target, so an interrupted write cannot leave a half-written
file. A rename only needs permission on the directory, though, so a file
made read-only with `chmod 444` was rewritten anyway. That covered a
`validate --out` report and a canonical results file from `run_matrix.py`.
A plain file write refuses in that case, and both tools already treat an
unwritable output as an I/O error with exit 2. The helper now checks that
an existing target is writable before it starts. Both cases now exit 2 and
leave the file as it was. New files and writable files behave as before.
This ports the prompt-regression-suite#318 fix. PR #329.

## 2026-12-01 — `--out /dev/null` works, and a named pipe stays a pipe (#330)

Every write goes through a helper that writes a temporary file next to the
target and renames it into place. That is the right thing for an ordinary
file and the wrong thing for a device or a named pipe. With `--out /dev/null`
the helper tried to create its temporary file inside `/dev`, was refused,
and `validate` exited 2. With a named pipe (FIFO) the rename replaced the
pipe with an ordinary file, so the program reading the pipe never received
anything. A plain file write handles both correctly. The helper now checks
the target first: if it already exists and is not an ordinary file or a
directory, the text is written straight into it, with no temporary file and
no rename. Ordinary files, new files, read-only files and directories behave
exactly as before. Ten new tests cover `/dev/null`, a link to `/dev/null`,
pipes with a reader, and `validate --out /dev/null`; the pipe tests use a
reader thread with a timeout so they cannot hang. The same rule was applied
to the sibling repos on the same night. PR #332.

## 2026-12-01 — The committed notebook no longer shows a matplotlib warning above the latency chart (#331)

The comparison notebook is committed with its outputs so a reviewer sees the
charts without installing jupyter. The latency chart cell labelled its x
ticks without first fixing where the ticks are, which the other two chart
cells already did. Matplotlib warns about that, and the warning, with a
kernel temp path, was committed as an output block above chart 3. The cell
now sets the tick positions before the labels, and the notebook was rebuilt
and re-executed with the two documented commands. The chart is the same:
the old and new cell draw a byte-identical figure. I re-executed with
matplotlib 3.10.9, the version the committed images were made with, because
3.11.2 draws every figure one pixel larger and would have rewritten all
three images for no reason related to this issue. The results files were
not re-run, so no published number changed. A new test that reads the
notebook as plain JSON fails if any committed output is a warning or an
error; it runs in CI's default install, where the other notebook tests
skip. Two more tests execute the cells and check that nothing warns and
that the latency chart keeps its ticks and labels. PR #333.

## 2026-12-03 — `--out /dev/stdout` works whether stdout is piped or redirected to a file (#334)

`validate --out /dev/stdout` exited 0 when its caller piped stdout and 2
when its caller redirected stdout to a file. With a redirect, the operating
system reports the redirected file when asked about `/dev/stdout`, so the
write helper took it for an ordinary file and tried to create its temporary
file inside `/dev/fd/`, which is not possible. The helper now checks first
whether the path it was given is a name for an open descriptor
(`/dev/stdout`, `/dev/stderr`, `/dev/fd/N`, the `/proc` spellings on Linux,
or a symlink to any of them). If it is, the text is written to that
descriptor directly, with no temporary file and no rename. Nothing is
truncated: with `--out /dev/stdout >> log`, the earlier lines of the log
stay and the report follows them. That is a deliberate difference from
Python's own `Path.write_text("/dev/stdout")` on Linux, which empties the
file first, and the docstring says so. Ordinary files behave as before.

On macOS, the redirect, append, `/dev/stderr` and `/dev/fd/3` commands all
went from exit 2 to exit 0 with the full 51-byte report. The 44 new tests
run the real command under a shell that does the redirection. Linux could
not be run locally, so the pull request's CI run was the Linux measurement:
all 44 ran there, including the two `/proc` tests that skip on macOS, and
passed on Python 3.11 and 3.12. The fix was started by a session that was
interrupted on 2026-12-02 and was verified and finished in this one. The
seven sibling repos that carry the same helper are not changed here.
PR #335.

## 2026-12-07 — `--ks` with thousands of digits exits 2 instead of a traceback; the atomic-write paragraph matches the code (#336)

`scripts/run_matrix.py --ks` followed by an integer of more than 4300
digits exited 1 with a Python traceback. Python refuses to convert a
decimal string that long, and the conversion sat on a line no error
handler covered, so this was the one `--ks` mistake that did not get the
script's usual `::error::` line and exit 2. The conversion is now handled.
The message names the element by its first 12 characters and its digit
count, because echoing 5000 digits would bury the message. Measured on
macOS with Python 3.12.12: the 5000-digit value went from exit 1 with a
traceback to exit 2 with one error line, and no results directory is
created.

The script has no other integer flag, `python -m chunking_lab.validate`
has none, and the notebook builder takes no flags; the notebook cells
convert the k keys of the results files, which is a file read and was
left alone.

The same issue reported a stale sentence in `docs/architecture.md`
section 5, which said the write helper uses a `<dest>.tmp` file. The
paragraph now says what the helper does today: the hidden
`.<base>.<hex>.tmp` temp name, the two commands that call it, and that a
device, a FIFO or a descriptor name such as `/dev/stdout` is written
directly with no temp file.

Nine new tests run the script in a child process with the interpreter's
limit set to 640 digits on the command line, so they do not depend on the
default. With the script change reverted, 6 go red and 3 stay green as
intended controls. The script change was started by a session interrupted
on 2026-12-04; this session checked it, added the tests and the
documentation, and finished. PR #337.

## 2026-12-08 — Text written to `/dev/stdout` now follows what the process already printed (#338)

When a destination is `/dev/stdout`, `/dev/fd/N` or a symlink to one,
`atomic_write_text` writes to a duplicate of that descriptor (#334). It
did not flush Python's own output buffer first. With stdout going to a
pipe or a file, lines the process had already printed were still waiting
in that buffer, so the helper's text came out ahead of them. Measured on
macOS with Python 3.12.12: a script that printed two lines and then wrote
a JSON line to `/dev/stdout` produced the JSON line first, for `| cat`,
for `> file` and for `>> file`. Through the command line this showed up
when `summary.md` in the results directory was a symlink to
`/dev/stdout`: `scripts/run_matrix.py` printed the summary before the
five per-strategy lines it had printed earlier.

The helper now flushes `sys.stdout` and `sys.stderr` before it duplicates
one of the process's own descriptors. It also flushes the interpreter's
original streams, for a caller that printed and then swapped
`sys.stdout`. It flushes whatever the descriptor number is, because
`3>&1` makes descriptor 3 the same pipe as stdout. A stream that is
`None` (the descriptor was closed when Python started), closed, detached
or failing to flush is skipped, and the write goes ahead. After the
change every case above prints in program order.

The sibling fix in rag-production-kit (#449) also changed that repo's
`check_writable`. This repo has no such function, and its writer already
duplicated the descriptor, so the flush was the only missing piece.

The new test file has 35 cases; 34 run on macOS and one, the
`/proc/self/fd/1` spelling, runs only on Linux. With the source change
reverted, 9 fail and 25 pass. The 25 are two intended controls and 23
cases that protect the fix from raising on a stream it cannot flush;
with the `None` check and the error handling removed from the fix, 18
cases fail. Full suite: 2538 passed and 16 skipped before, 2572 passed
and 17 skipped after. PR #339.

## 2026-12-10 — `validate` with an unwritable stdout exits 2 (#340)

`python -m chunking_lab.validate <file>` without `--out` wrote its report
with a bare `sys.stdout.write`. With stdout closed (`>&-`) a clean file
exited 1, the code that means "findings", with a traceback. With stdout a
pipe whose reader had gone, the command exited 120, because the failure only
surfaced when the interpreter flushed at exit. `--out /dev/stdout` already
exited 2 with one line in both cases.

The default destination now behaves the same way. The write and the flush
are inside one guard, a missing `sys.stdout` counts as a write failure, and
the command prints `failed to write the report to stdout: <reason>` and
exits 2. After a failed flush the stream is pointed at the null device so
the interpreter's own flush at exit cannot fail again and overwrite the exit
status. The error line is written so it cannot raise when stderr is
unwritable too.

36 new test cases; 29 run on macOS and 7 need `/dev/full`, which only Linux
has, so those first run in CI. With the source change reverted, 24 fail and
5 pass as controls. The suite is 2601 passed, 24 skipped on Python 3.11 and
3.12 (2572 passed, 17 skipped on main).

The code and tests were written by the 2026-12-09 session, which was
interrupted before committing. This session reproduced the issue on main,
ran the revert probe and the gates, and kept the change as written.
`scripts/run_matrix.py` under a broken pipe is out of scope, as the issue
says. PR #341.

## 2026-12-15 — `run_matrix.py` finishes on a stdout that is not UTF-8 (#342)

`scripts/run_matrix.py` prints one progress line per strategy, and that line
contains an arrow character. When stdout could not encode it
(`PYTHONIOENCODING=ascii`, or an ISO-8859-1 locale) the first progress line
raised `UnicodeEncodeError` after the first strategy's JSON was already on
disk. The run ended with a traceback at exit 1, with four JSONs and the
summary missing. `--help` crashed the same way on the em dashes in the
module docstring. #325 had made the path in the progress line safe, but
only for a UTF-8 stream: `display_path` encodes to UTF-8, so it does nothing
for a character the stream's own encoding lacks.

`main` now runs with `sys.stdout` switched to the `backslashreplace` error
handler, the one `sys.stderr` always uses, and the stream's previous handler
is put back when `main` returns. The helper is
`io_utils.backslashreplace_stdout`, applied as a decorator so the body of
`main` is untouched. On an ASCII stdout the arrow prints as `→`; on a
UTF-8 stdout the output is the same as before. The JSON and summary files
are written as UTF-8 either way.

The issue asked for a sweep of the other entry points. `chunking_lab.validate`
prints ASCII text only; with a non-ASCII queries path on an ASCII stdout it
exits 2 with one line, which is what #340 decided, so it was left alone.
`notebooks/_build_notebook.py` prints only `wrote <path>`, and
`scripts/capture_demo.sh` prints through shell `printf`, which writes bytes.
Neither was changed, and the notebook builder was not run.

19 new test cases. The child-process ones set `PYTHONIOENCODING` themselves,
so they do not depend on the machine's locale. With `run_matrix.py` reverted,
12 fail and 7 pass; the 7 are four controls and three unit tests of the
helper, which that probe left in place. The suite is 2620 passed, 24 skipped
on Python 3.11 and 3.12. Linux was not run locally. PR #343.

## 2026-12-22 — The invisible-character lint now covers every default-ignorable character (#344)

The golden-data lint refuses invisible characters in the three matched
fields (`id`, `expected_doc`, `expected_snippet`). Its rule was two Unicode
general categories: `Cf` (#162) and the non-whitespace part of `Cc` (#171).
Unicode's own list of code points that render as nothing is the
`Default_Ignorable_Code_Point` property, and that list is not two
categories. It also holds the variation selectors, U+034F, the four Hangul
fillers and a set of reserved code points. U+FE0F is the likely one in
practice, because it follows any emoji pasted from a chat.

On main, q01 with U+FE0F, U+034F or U+3164 appended to `expected_snippet`
validated CLEAN, loaded, and scored recall 1.000 and snippet-hit 0.000 at
k=30. U+FE0F appended to `expected_doc` gave recall 0.000 and snippet-hit
1.000. Two rows with ids `q01` and `q01` plus U+FE0F both loaded.

`chunking_lab/queries.py` now carries the property as a table of 17 ranges
(4174 code points), because `unicodedata` does not expose it. The table was
extracted from `DerivedCoreProperties.txt` for Unicode 14.0.0, 15.0.0,
15.1.0, 16.0.0 and 17.0.0 and is identical in all five; a constant beside it
names those versions. `_is_invisible` is the union of the two old rules and
the table, so `Query`, `load_queries` and `validate_queries` refuse the same
rows with the existing `invisible_char_<field>` code. The `Cf` rule stays
because some `Cf` characters, such as U+0600, are not in the property.

Two things were left out on purpose. There is no exception for U+FE0F after
an emoji; U+200D was already refused, so this is consistent, and an
exception would be a decision. Nothing compares the table to the
interpreter's Unicode version at run time, so a future Unicode version that
changes the property needs the extraction run again.

85 new test cases. With the new arm removed from `_is_invisible`, 47 fail
and 38 pass; the 38 are 15 tests of the table itself and 23 controls. The
suite is 2705 passed, 24 skipped on Python 3.11 and 3.12. Linux and Python
3.13 were not run locally. On Python 3.14 one unrelated test,
`test_closed_stdout_object_returns_2`, fails on main as well. PR #345.

## 2026-12-23 — `validate` and `run_matrix.py` run when stderr is closed (#346)

When a process is started with stderr closed (`2>&-`), Python sets
`sys.stderr` to `None`. `python -m chunking_lab.validate` raised
`AttributeError` at its first `sys.stderr.write`: a file with findings
crashed before the `--out` report or the totals row was written, and a
missing queries file exited 1 instead of 2. `scripts/run_matrix.py --ks 0`
exited 1 the same way. Argparse does not crash in that state; it wrote its
usage text to stdout, 177 bytes for `validate` and 283 for `run_matrix.py`.

`chunking_lab/io_utils.py` now has `standing_in_for_a_missing_stderr`, a
context manager applied as a decorator to both `main` functions. While
`main` runs, a `sys.stderr` that is `None` is a stream that discards, and a
closed descriptor 2 is held open on the null device. Both are undone when
`main` returns or raises, so a program calling `main([...])` in process
finds its own state unchanged. A stderr that exists is not touched. The
shape is the one llm-eval-harness merged for its issue #488.

The descriptor part matters because the operating system gives the next
opened file the lowest free number. Before the fix the temp file behind
`validate --out`, and the reservation and all six temp files of a matrix
run, were opened on descriptor 2. After it, only the null device is.

`notebooks/_build_notebook.py` was left alone. It writes nothing to stderr
and exits 0 with the same stdout either way, but it does open
`comparison.ipynb` on descriptor 2 under `2>&-`. It does not import
`chunking_lab` and needs the optional `notebook` extra.

33 new test cases, most of them running the command in two child
processes, one with stderr on the null device and one with descriptor 2
closed, and comparing stdout, files and exit code. With the three source
files restored from main, 24 fail and 9 pass; the 9 are controls. The suite
is 2738 passed, 24 skipped on Python 3.11 and 3.12. Linux was not run
locally. PR #347.

## 2026-12-24 — Whitespace at either end of an `id` or `expected_doc` is refused (#348)

A query row whose `expected_doc` had a leading or trailing space loaded,
validated clean at exit 0, and scored recall 0.000. Both readers called
`str.strip()`, but only to ask whether a field was empty, so `"01_hnsw.md "`
passed, and the invisible-character rule skips every whitespace character.
With one space appended to every `expected_doc` in `data/queries.jsonl`,
recall@5 for the fixed-size strategy went from 0.917 to 0.000 and
`validate` printed `findings=0`. Only `validate --corpus-dir` noticed, as
twelve `expected_doc_not_found` findings.

`Query` now raises for whitespace at the start or end of an `expected_doc`
or an `id`, and `validate` reports `edge_whitespace_<field>` and exits 1
with and without `--corpus-dir`. Whitespace means any character
`str.isspace()` recognises. The value is refused, not stripped, the same
way a trailing zero-width space is.

`id` is covered because it is the key the duplicate check compares. On
main, the twelve rows plus the q01 row repeated under the id `"q01 "` loaded
and published `n_queries=13` and recall@5 0.846. Nothing joins on the id
after that; the uniqueness check is what a padded id gets past.

`expected_snippet` and `question` are unchanged. A snippet is a substring
of chunk text and may begin or end with a space or a newline, and a
question is embedded and never compared. Whitespace inside an `id` or an
`expected_doc` is also still accepted, because a file name may contain a
space.

179 new test cases. With the two source files restored from main, 144 fail
and 35 pass; the 35 are controls for the behaviour that must not change.
The architecture document now says twenty-seven finding codes. The suite is
2917 passed, 24 skipped on Python 3.11 and 3.12. Linux was not run locally.
PR #349.
