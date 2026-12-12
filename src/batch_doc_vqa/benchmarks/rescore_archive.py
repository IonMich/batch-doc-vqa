"""Rescore a finalized legacy archive from saved local predictions, without inference."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .cohorts import select_latest_cohorts
from .pareto_plot import calculate_pareto_frontier
from .published_runs import (
    DEFAULT_DATASET_SOURCE, DEFAULT_PUBLISHED_ROOT, build_archive_manifest,
    build_dataset_provenance, build_sanitized_request_evidence,
    load_complete_archive_manifest, load_published_summaries, make_published_run_summary,
    published_summary_path, summary_to_run_info,
)
from .table_generator import BenchmarkTableGenerator
from ..utils.string_matching import score_documents

METRICS = (
    "id_top1", "digit_top1", "lastname_top1", "id_avg_lev",
    "lastname_avg_lev", "docs_detected",
)


def _same_evidence(saved, observed):
    # Legacy evidence sometimes accumulated floating-point totals in a different order.
    if isinstance(saved, dict) and isinstance(observed, dict):
        return saved.keys() == observed.keys() and all(
            _same_evidence(saved[key], observed[key]) for key in saved
        )
    if isinstance(saved, float) and isinstance(observed, (float, int)):
        return math.isclose(saved, observed, rel_tol=1e-12, abs_tol=1e-12)
    return saved == observed


def _csv_text(rows, fieldnames=None):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _json_text(data):
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def frontier_rows(summaries, phase, previous=None):
    # Adding one constant scorer version preserves equality of cohort fingerprints.
    # Use the same cohort selection, medians and log-cost eligibility as the plots.
    generator = BenchmarkTableGenerator(interactive=False, cache_results=False, write_metadata=False)
    runs = [summary_to_run_info(s) for s in summaries]
    cohorts = select_latest_cohorts(runs, model_key_getter=generator._get_model_key)
    rows = []
    points = []
    for model, cohort in cohorts.items():
        entries = []
        for run in cohort.runs:
            summary = previous[run["run_name"]] if previous is not None else run["published_summary"]
            entries.append({"run_info": run, "stats": summary["stats"]})
        stats = generator._aggregate_cohort_stats(entries)
        if stats["cost_status"] in {"precise", "estimated"} and stats["total_cost"] > 0:
            points.append((model, stats))
    for metric in ("id_top1", "id_avg_lev"):
        coordinates = [(stats["total_cost"], stats[metric]) for _, stats in points]
        for i in calculate_pareto_frontier(coordinates, maximize_y=metric == "id_top1"):
            model, stats = points[i]
            rows.append(dict(phase=phase, metric=metric, model=model,
                             total_cost=stats["total_cost"], value=stats[metric]))
    return rows


def _save(path, content, check):
    if path.exists() and path.read_bytes() == content.encode("utf-8"):
        return
    if check:
        raise ValueError(f"Missing or stale migration output: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def rescore_archive(*, baseline, sources, labels, dataset_source, output, report_dir, check=False):
    """Validate all inputs before replacing summaries. Write the archive manifest last."""
    archive = load_complete_archive_manifest(baseline / "runs", baseline / "archive.json")
    dataset = archive["dataset"]
    historical = load_published_summaries(baseline / "runs")
    if any(s.get("scoring_version") for s in historical):
        raise ValueError("Supply the original finalized roster-scored archive as the baseline")
    source_manifests = []
    for runs_dir, manifest in sources:
        provenance = build_dataset_provenance(
            manifest, labels, dataset_id=dataset["dataset_id"], dataset_source_file=dataset_source,
        )
        if provenance != dataset:
            raise ValueError("Manifest, ground truth or source PDF differs from the archived dataset")
        with manifest.open(newline="", encoding="utf-8") as source:
            names = {Path(r["filename"]).name: int(r["page"]) for r in csv.DictReader(source)}
        if len(names) != dataset["manifest_rows"]:
            raise ValueError("Duplicate manifest basenames prevent portable matching")
        source_manifests.append((runs_dir, manifest, names))

    summaries, audit, missing = [], [], []
    for old in historical:
        name = old["run_name"]
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Unsafe archived run name")
        scope = old["request_scope"]
        reasons = []
        for index, (runs_dir, manifest, names) in enumerate(source_manifests, 1):
            path = runs_dir / name / "results.json"
            if not path.is_file():
                reasons.append(f"source {index} missing results.json")
                continue
            try:
                raw = json.loads(path.read_bytes())
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                reasons.append(f"source {index} unreadable results.json")
                continue
            expected = {key for key, page in names.items() if page in scope["pages"]}
            if (not isinstance(raw, dict) or len(raw) != len(expected)
                    or {Path(key).name for key in raw} != expected):
                reasons.append(f"source {index} request filenames differ from manifest")
                continue
            if not _same_evidence(old["request_evidence"], build_sanitized_request_evidence(raw)):
                reasons.append(f"source {index} aggregate request evidence differs")
                continue
            scores = score_documents(raw, str(manifest), str(labels))
            break
        else:
            missing.append(f"{name}: {', '.join(reasons)}")
            continue

        summary = make_published_run_summary(
            old, {**old["stats"], **scores}, dataset,
            request_evidence=old["request_evidence"], request_scope=scope,
        )
        summaries.append(summary)
        row = dict(run_name=name, source_index=index, expected_requests=scope["expected_requests"],
                   observed_requests=len(raw), expected_documents=scores["expected_docs_count"],
                   legacy_retained_documents=old["stats"]["docs_detected_count"],
                   missing_id_fields=scores["missing_id_count"], missing_name_fields=scores["missing_name_count"],
                   roster_id_exact_pct=scores["roster_id_exact_pct"])
        for metric in METRICS:
            row[f"{metric}_before"] = old["stats"][metric]
            row[f"{metric}_after"] = scores[metric]
            row[f"{metric}_delta"] = scores[metric] - old["stats"][metric]
        audit.append(row)
    if missing:
        raise ValueError("Unreplayable published runs:\n" + "\n".join(missing))

    manifest = build_archive_manifest(summaries, dataset)
    files = {published_summary_path(output / "runs", s["run_name"]): _json_text(s) for s in summaries}
    if set((output / "runs").glob("*.json")) - files.keys():
        raise ValueError("Destination contains runs outside the baseline archive")
    if baseline.resolve() == output.resolve():
        raise ValueError("Use a separate output directory to preserve the historical baseline")
    files[report_dir / "run_changes.csv"] = _csv_text(audit)
    frontier = frontier_rows(summaries, "before", {s["run_name"]: s for s in historical})
    frontier.extend(frontier_rows(summaries, "after"))
    files[report_dir / "pareto_frontiers.csv"] = _csv_text(
        frontier, ["phase", "metric", "model", "total_cost", "value"],
    )
    files[output / "archive.json"] = _json_text(manifest)
    for path, content in files.items():
        _save(path, content, check)
    return len(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Legacy archive directory with archive.json")
    parser.add_argument("--source", type=Path, nargs=2, action="append", required=True,
                        metavar=("RUNS_DIR", "DOC_INFO_CSV"), help="Repeat in source priority order")
    parser.add_argument("--test-ids", type=Path, default=Path("tests/data/test_ids.csv"))
    parser.add_argument("--dataset-source", type=Path, default=DEFAULT_DATASET_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_PUBLISHED_ROOT)
    parser.add_argument("--report-dir", type=Path, default=Path("benchmarks/audits/issue-6"))
    parser.add_argument("--check", action="store_true", help="Compare calculated artifacts without writing them")
    args = parser.parse_args()
    count = rescore_archive(baseline=args.baseline, sources=args.source, labels=args.test_ids,
                            dataset_source=args.dataset_source, output=args.output, report_dir=args.report_dir,
                            check=args.check)
    print(f"Verified {count} published runs against their saved predictions.")


if __name__ == "__main__":
    main()
