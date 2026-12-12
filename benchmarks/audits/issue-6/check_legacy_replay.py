"""Run with the starting commit's src directory on PYTHONPATH to audit the baseline."""
import argparse
import contextlib
import csv
import io
import json
import math
import tempfile
from pathlib import Path

from batch_doc_vqa.benchmarks.table_generator import BenchmarkTableGenerator
from batch_doc_vqa.utils.string_matching import get_llm_distances, get_llm_ids_and_fullnames, get_matches


def replay(generator, results_path, manifest, labels, expected_docs):
    with contextlib.redirect_stdout(io.StringIO()):
        predictions = get_llm_ids_and_fullnames(str(results_path), str(manifest))
        distances = get_llm_distances(predictions, str(manifest), str(labels))
        return generator._calculate_stats(get_matches(distances), distances, expected_docs_count=expected_docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--source", type=Path, nargs=2, action="append", required=True)
    args = parser.parse_args()
    if BenchmarkTableGenerator.SCORING_VERSION != "relaxed-surname-v1":
        raise RuntimeError("Set PYTHONPATH to src from commit 4db392b")
    previous = {}
    for path in (args.baseline / "runs").glob("*.json"):
        summary = json.loads(path.read_bytes())
        previous[summary["run_name"]] = summary
    with Path(__file__).with_name("run_changes.csv").open(newline="") as stream:
        audit = list(csv.DictReader(stream))
    if {r["run_name"] for r in audit} != previous.keys():
        raise ValueError("Audit and baseline contain different runs")

    differences = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        generator = BenchmarkTableGenerator(str(root / "runs"), interactive=False)
        for row in audit:
            name = row["run_name"]
            folder, manifest = args.source[int(row["source_index"]) - 1]
            stats = replay(generator, folder / name / "results.json", manifest,
                           Path("tests/data/test_ids.csv"), int(row["expected_documents"]))
            for metric, value in stats.items():
                published = previous[name]["stats"][metric]
                if not math.isclose(value, published, abs_tol=1e-10):
                    differences.append(dict(run_name=name, metric=metric, published=published, replay=value))

        manifest = root / "doc_info.csv"
        manifest.write_text("doc,page,filename\n0,1,a.png\n0,3,b.png\n1,1,c.png\n1,3,d.png\n")
        labels = root / "labels.csv"
        labels.write_text("doc,student_id,student_full_name\n0,10101010,Aster Reed\n1,92929292,Birch Vale\n")
        controls = {}
        for case, (first, second) in {
            "correct": ("10101010", "92929292"), "swapped": ("92929292", "10101010"),
            "duplicate": ("10101010", "10101010"), "missing": ("10101010", None),
        }.items():
            data = {}
            for files, identifier, name in (("ab", first, "Aster Reed"), ("cd", second, "Birch Vale")):
                if identifier is not None:
                    for key in files:
                        data[f"{key}.png"] = [{"university_id": identifier, "student_full_name": name}]
            path = root / "synthetic.json"
            path.write_text(json.dumps(data))
            controls[case] = replay(generator, path, manifest, labels, 2)["id_top1"]
    print(json.dumps({"runs_replayed": len(audit), "discrepancies": differences, "control_id_top1": controls},
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
