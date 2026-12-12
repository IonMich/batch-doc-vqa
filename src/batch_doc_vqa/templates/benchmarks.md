# Comprehensive Benchmark Results

This document contains benchmark results for a specific batch document VQA scoring setup.

Scoring dataset:

- **Document manifest**: `{{DOC_INFO_FILE}}`
- **Ground truth**: `{{TEST_IDS_FILE}}`
- **Logical documents**: **{{EXPECTED_DOCS}}**

## Test Configuration

All VLM runs use the following consistent configuration:
- **# samples**: 1 per requested page
- **Structured output**: JSON schema enforcement via OpenRouter structured outputs or outlines library
- **Target fields**: Determined by the selected extraction preset and scoring dataset
- **Regex pattern**: Yes for local models with outlines, No for API models with structured outputs

{{BASELINE_SECTION}}

## Key Metrics

Every labeled document contributes once. IDs come from page 3 and surnames from page 1. Missing fields are scored as empty strings.

- **8-digit id_top1** measures exact ID matches against the same document’s label.
- **digit_top1** measures matching positions across eight digits per labeled document. For this metric only, nonempty digit strings retain the historical alignment (first eight characters, left padded with zeros). An absent or nonnumeric ID earns zero digit credit.
- **lastname_top1** uses the case-insensitive compound and hyphenated surname rules on the selected name.
- **ID Avg d_Lev** and **Lastname Avg d_Lev** are mean edit distances to the document’s labeled ID and relaxed surname. Lower is better.
- **Docs detected** counts documents whose ID is within three edits of the label or whose relaxed surname matches exactly.
- **Runtime**: Processing time for the entire dataset
- **Cost per image**: Average cost per document image processed
- **Total cost**: Total cost for processing all scored documents

**Bold** values indicate the best performance for each metric.

## Complete Results
