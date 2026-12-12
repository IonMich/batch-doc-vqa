import json
import tempfile
import unittest
from pathlib import Path

from batch_doc_vqa.benchmarks.table_generator import BenchmarkTableGenerator
from batch_doc_vqa.utils.string_matching import score_documents


class DocumentScoringTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.manifest = root / "doc_info.csv"
        self.labels = root / "labels.csv"
        # Text keys "01" and "1" are distinct. Neither file's order encodes the join.
        self.manifest.write_text("doc,page,filename\n1,3,d.png\n01,1,a.png\n1,1,c.png\n01,3,b.png\n")
        self.labels.write_text("doc,student_id,student_full_name\n01,01234567,Aster Reed\n1,98765432,Birch Vale\n")
        self.generator = BenchmarkTableGenerator(
            str(root / "runs"), interactive=False, write_metadata=False,
        )
        self.run_name = "fictional_20260101_000000"
        manager = self.generator.run_manager
        (manager.base_output_dir / self.run_name).mkdir()
        manager.save_run_config(self.run_name, {
            "run_info": {"run_name": self.run_name, "timestamp": "20260101_000000"},
            "model": {"org": "example", "model": "fixture", "variant": None},
            "additional": {"doc_info_file": str(self.manifest), "pages": [1, 3]},
            "environment": {"runtime": "1 second"},
        })

    @staticmethod
    def entry(identifier, name):
        return [{"university_id": identifier, "student_full_name": name,
                 "_token_usage": {"actual_cost": 0.01}}]

    def native_stats(self, results):
        manager = self.generator.run_manager
        manager.save_results(self.run_name, results)
        return self.generator.compute_run_stats(manager.list_runs()[0], str(self.manifest), str(self.labels))

    def test_correct_swapped_duplicate_and_missing(self):
        # These controls can also run through the historical evaluator.
        self.manifest.write_text("doc,page,filename\n0,1,a.png\n0,3,b.png\n1,1,c.png\n1,3,d.png\n")
        first, second = "10101010", "92929292"
        self.labels.write_text(f"doc,student_id,student_full_name\n0,{first},Aster Reed\n1,{second},Birch Vale\n")
        for case, ids, expected, roster in [
            ("correct", (first, second), 100, 100),
            ("swapped", (second, first), 0, 100),
            ("duplicate", (first, first), 50, 100),
            ("missing", (first, None), 50, 50),
        ]:
            with self.subTest(case=case):
                results = {f"old/location/{key}.png": self.entry(ids[0], "Aster Reed") for key in "ab"}
                if ids[1] is not None:
                    results.update({f"{key}.png": self.entry(ids[1], "Birch Vale") for key in "cd"})
                stats = self.native_stats(results)
                self.assertEqual(stats["expected_docs_count"], 2)
                self.assertEqual(stats["id_top1"], expected)
                self.assertEqual(stats["roster_id_exact_pct"], roster)
                if case == "missing":
                    self.assertEqual(stats["digit_top1"], 50)
                    self.assertEqual(stats["id_avg_lev"], 4)
                    self.assertEqual(stats["lastname_top1"], 50)
                    self.assertEqual(stats["lastname_avg_lev"], 2)
                    self.assertEqual(stats["docs_detected_count"], 1)

    def test_preselected_pages_ignore_correct_answers_elsewhere(self):
        raw = {
            "a.png": self.entry("01234567", "Aster Vale"),
            "b.png": self.entry("98765432", "Aster Reed"),
            "c.png": self.entry("98765432", "Birch Reed"),
            "d.png": self.entry("01234567", "Birch Vale"),
        }
        stats = self.native_stats(raw)
        self.assertEqual((stats["id_top1"], stats["lastname_top1"], stats["docs_detected"]), (0, 0, 0))
        self.assertEqual(stats["roster_id_exact_pct"], 100)
        self.assertEqual(self.native_stats(dict(reversed(list(raw.items())))), stats)
        # Both selected pages are absent for one field, while the other can still score.
        stats = self.native_stats({"a.png": self.entry("01234567", "Aster Reed"),
                                   "c.png": self.entry("98765432", "Birch Vale")})
        self.assertEqual((stats["id_top1"], stats["lastname_top1"], stats["missing_id_count"]), (0, 100, 2))

    def test_detection_uses_near_id_or_relaxed_surname_from_own_pages(self):
        stats = self.native_stats({"a.png": self.entry("", "Other Reed"),
                                   "d.png": self.entry("98765000", "Wrong Surname")})
        self.assertEqual(stats["docs_detected_count"], 2)
        self.assertEqual(stats["id_top1"], 0)

    def test_local_table_counts_missing_documents_and_excludes_partial_cost_from_plot(self):
        self.native_stats({"a.png": self.entry("", "Aster Reed"), "b.png": self.entry("01234567", "")})
        result = self.generator.build_run_stats(doc_info_file=str(self.manifest), test_ids_file=str(self.labels))
        stats = result["example/fixture"]["stats"]
        self.assertEqual(stats["id_top1"], 50)
        self.assertEqual(stats["docs_detected_count"], 1)
        self.assertEqual(stats["cost_status"], "partial")
        self.assertIsNone(stats["total_cost"])

    def test_failed_malformed_and_empty_predictions(self):
        failed = self.entry("01234567", "Aster Reed")
        failed[0]["_parse_failed"] = True
        stats = self.native_stats({"a.png": failed, "b.png": failed, "d.png": self.entry(98765432, None)})
        self.assertEqual((stats["id_top1"], stats["digit_top1"], stats["lastname_top1"]), (0, 0, 0))
        stats = self.native_stats({})
        self.assertEqual((stats["id_avg_lev"], stats["docs_detected_count"]), (8, 0))

    def test_label_with_no_manifest_rows_is_still_scored(self):
        self.manifest.write_text("doc,page,filename\n01,1,a.png\n01,3,b.png\n")
        stats = self.native_stats({"a.png": self.entry("", "Aster Reed"), "b.png": self.entry("01234567", "")})
        self.assertEqual((stats["id_top1"], stats["expected_docs_count"]), (50, 2))

    def test_duplicate_manifest_slot_and_duplicate_label_rejected(self):
        with self.manifest.open("a") as out:
            out.write("01,3,e.png\n")
        with self.assertRaisesRegex(ValueError, "one distinct filename"):
            score_documents({}, str(self.manifest), str(self.labels))
        with self.labels.open("a") as out:
            out.write("01,01234567,Aster Reed\n")
        with self.assertRaisesRegex(ValueError, "one row"):
            score_documents({}, str(self.manifest), str(self.labels))

    def test_unselected_page_cannot_supply_another_documents_id_by_basename(self):
        # A saved page-2 prediction has the same basename as the missing
        # page-3 prediction for a different document.
        with self.manifest.open("a") as out:
            out.write("1,2,other/b.png\n")
        raw = {"other/b.png": self.entry("01234567", "")}
        with self.assertRaisesRegex(ValueError, "Manifest basenames"):
            score_documents(raw, self.manifest, self.labels)

    def test_duplicate_result_basenames_rejected_even_with_an_exact_path(self):
        raw = {
            str(self.manifest.parent / "b.png"): self.entry("01234567", ""),
            "elsewhere/b.png": self.entry("98765432", ""),
        }
        with self.assertRaisesRegex(ValueError, "Result basenames"):
            score_documents(raw, self.manifest, self.labels)

    def test_blank_page_cannot_silently_exclude_valid_manifest_rows(self):
        with self.manifest.open("a") as out:
            out.write("1,,cover.png\n")
        raw = {"b.png": self.entry("01234567", "")}
        with self.assertRaisesRegex(ValueError, "integer page"):
            score_documents(raw, self.manifest, self.labels)

    def test_legacy_cache_never_supplies_corrected_scores(self):
        raw = {"b.png": self.entry("98765432", ""), "d.png": self.entry("01234567", "")}
        self.native_stats(raw)
        cache = self.generator.run_manager.base_output_dir / self.run_name / "table_results.json"
        stale = json.loads(cache.read_bytes())
        stale.update(id_top1=100.0, _scoring_version="relaxed-surname-v1")
        cache.write_text(json.dumps(stale))
        self.assertEqual(self.native_stats(raw)["id_top1"], 0)
