# q11 document-keyed scoring audit

Two of 143 published runs changed exact-ID accuracy. The starting archive credited 3,465 exact IDs across 4,575 retained document results (75.74%). Comparing against each document’s own label gives 3,458 across all 4,576 expected results (75.57%). Those results are repeated measurements on the same 32 quizzes.

| Published run | Previous exact ID | Document exact ID | Change |
| --- | ---: | ---: | ---: |
| `moonshotai-kimi-k3_20260804_040845` | 29/32 (90.625%) | 22/32 (68.750%) | −21.875 pp |
| `mistralai-mistral-small-2603_20260317_171029` | 8/31 (25.806%) | 8/32 (25.000%) | −0.806 pp |

For Kimi K3, 29 documents had an ID somewhere on pages 1 or 3 that matched someone on the roster. Restricting the read to page 3 leaves 27 roster matches. Five of those IDs belong to another document, leaving 22 correct assignments. Mistral Small returned all 64 requests. Its previous scorer dropped one document because neither its ID nor its surname qualified as a match. The exact-ID numerator stays at eight.

All four GPT-5.6 runs retain their published exact-ID scores. Fixed page-1 surname selection also changes surname accuracy in three of those runs. [Per-run before and after values](run_changes.csv)

## Scores and frontiers

The table gives unweighted means over the same 143 runs. Percentage columns use percentage points for changes. Distances use edits per document.

| Metric | Published mean | Corrected mean | Runs changed |
| --- | ---: | ---: | ---: |
| Exact ID (%) | 75.727 | 75.568 | 2 |
| Digit accuracy (%) | 91.999 | 91.988 | 13 |
| Relaxed surname accuracy (%) | 97.331 | 93.859 | 96 |
| Mean ID edit distance | 0.4040 | 0.4091 | 11 |
| Mean surname edit distance | 0.0593 | 0.1316 | 101 |
| Documents detected (%) | 99.978 | 99.891 | 3 |

The regenerated table has 107 model configurations. The log-cost plots include 106 configurations with positive costs. One verified-zero-cost configuration appears in the table. Both before and after, the exact-ID frontier contains seven points and the ID-distance frontier contains six. Each point has the same model, cost and score in both calculations. Qwen3.6-35B-A3B is the least expensive plotted configuration with 32/32 exact IDs at $0.082041071 total. [Frontier coordinates](pareto_frontiers.csv) · [Complete table](../../../BENCHMARKS.md) · [Interactive plot](../../../docs/pareto.html)

Replaying the scorer from the starting commit reproduced every published exact-ID, surname, distance and detection value. It reproduced 139 of 143 published digit scores. These four digit discrepancies predate the change. The per-run CSV uses the published value as its “before” column. [Legacy replay results](legacy_replay.json)

| Model | Published digit % | Starting code on saved predictions % | Corrected digit % |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash 1017 | 92.1875 | 94.140625 | 93.7500 |
| Gemini 3.8 Flash | 90.6250 | 92.187500 | 90.6250 |
| GPT-6 Luna | 74.609375 | 78.515625 | 78.1250 |
| GLM-5.3 Flash | 82.8125 | 90.625000 | 90.234375 |

## Scoring contract

The label CSV defines the denominator. The scorer joins on the text `doc` key, preserves leading zeros in IDs and rejects duplicate labels or ambiguous document/page assignments. Each run uses page 3 for the ID and page 1 for the name. A correct answer on the other page cannot rescue a selected page. The first saved sample per image supplies the fields, following the benchmark’s one-sample protocol.

Exact ID compares the full string. The positional digit metric retains the starting code’s alignment for nonempty ASCII digit strings (truncate to eight characters, then left pad). Missing, nonnumeric or failed reads receive zero digit credit. A missing ID contributes eight edits. A missing name contributes its relaxed-surname distance from the empty string. Detection requires an ID within three edits or an exact relaxed-surname match on the document’s own fields.

Offline callers can pass a saved results object or JSON path, manifest and labels to `batch_doc_vqa.utils.string_matching.score_documents`. The lower-level `get_llm_distances` now returns one row per labeled document. The manifest must use integer page numbers. Result lookup can fall back to filenames when directories differ, so basenames must be unique within the full manifest and within each results object.

The separate `roster_id_exact_pct` diagnostic reports the share of expected documents whose page-3 ID occurs anywhere on the roster. The notebook and roster-export CLI support inspection of candidate matches. Tables and plots use document accuracy. Scorer version `document-keyed-id-p3-name-p1-v1` is part of the published aggregation fingerprint and local cache validation.

Local scoring includes missing document responses. The local table can score partial manifest coverage and treats missing request costs as incomplete. The existing publication and failed-run eligibility checks still apply to archive admission.

| Synthetic two-document control | Legacy exact ID | Document exact ID | Page-3 roster diagnostic |
| --- | ---: | ---: | ---: |
| Correct IDs | 100% | 100% | 100% |
| Swapped IDs | 100% | 0% | 100% |
| First ID on both documents | 100% | 50% | 100% |
| One correct document, second response absent | 100% | 50% | 50% |

## Input inventory

The reference is the complete q11 archive at `4db392b33121deb4c0ac3b5a48c5ae2449627e6d`. Each source’s document/page structure, ground-truth hash and source PDF hash matched the archive. For every run, all result basenames matched the requested manifest pages and the aggregate response, timing, token, failure and cost evidence matched the saved summary. These aggregate checks cannot establish the exact text of an individual saved prediction.

| Input | Expected | Found | Missing |
| --- | ---: | ---: | ---: |
| Published run prediction files | 143 | 143 | 0 |
| Render-specific q11 manifests | 2 | 2 | 0 |
| Unique ground-truth documents | 32 | 32 | 0 |
| Stable source PDF | 1 | 1 | 0 |
| Requested page responses | 9,152 | 9,152 | 0 |

Source 1 in the CSV supplied the four GPT-5.6 runs. Source 2 supplied the other 139 runs. Each source uses its own render-specific filenames. Across all 4,576 selected ID fields, 22 are empty in 16 runs. Another 310 page-3 IDs have a nonempty digit string of a length other than eight. All 4,576 selected surname fields are present. The two missing-field columns in the per-run CSV give the exact inventory without identifying any document.

## Reproduce offline

The public archive contains aggregate results. Anyone with the locked environment can verify the generated tables and plots and run synthetic scorer tests from this checkout.

```sh
uv run --offline --no-sync update-benchmarks --source published --no-interactive --extra-id-lev-pareto --check
uv run --offline --no-sync python -m unittest discover -s tests
```

Replaying historical predictions additionally requires the original labels and source PDF, plus both manifests and saved predictions. Set `SOURCE_1` and `SOURCE_2` to local roots for the two sources in the CSV. Raw responses and manifests can stay outside the Git checkout.

From the corrected checkout, extract the original scorer and sanitized baseline archive into a scratch directory.

```sh
BASELINE_DIR=$(mktemp -d)
git archive 4db392b33121deb4c0ac3b5a48c5ae2449627e6d src benchmarks/published/q11 \
  | tar -xf - -C "$BASELINE_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_OFFLINE=1 UV_NO_SYNC=1

uv run --offline --no-sync python -m batch_doc_vqa.benchmarks.rescore_archive \
  --baseline "$BASELINE_DIR/benchmarks/published/q11" \
  --source "$SOURCE_1/tests/output/runs" "$SOURCE_1/imgs/q11/doc_info.csv" \
  --source "$SOURCE_2/tests/output/runs" "$SOURCE_2/imgs/q11/doc_info.csv"
```

Append `--check` to the migration command to compare all 143 summaries, the finalized manifest, the per-run CSV and both frontier comparisons against the checkout. The baseline directory must be distinct from the output archive. An unreplayable historical run stops the migration before it writes results and lists the source-specific missing or mismatched inputs.

Compare the output of this legacy replay with [the saved aggregate discrepancies](legacy_replay.json).

```sh
PYTHONPATH="$BASELINE_DIR/src" uv run --offline --no-sync python \
  benchmarks/audits/issue-6/check_legacy_replay.py \
  --baseline "$BASELINE_DIR/benchmarks/published/q11" \
  --source "$SOURCE_1/tests/output/runs" "$SOURCE_1/imgs/q11/doc_info.csv" \
  --source "$SOURCE_2/tests/output/runs" "$SOURCE_2/imgs/q11/doc_info.csv"
```

The migration preserves the archived run configuration, request evidence, request scope, costs and runtime. All calculations use saved local inputs. Published-only table and plot regeneration uses the corrected aggregate archive directly.
