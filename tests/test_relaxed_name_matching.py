from __future__ import annotations

import unittest

from batch_doc_vqa.utils.string_matching import get_relaxed_lastname_match, get_surname_candidates


class RelaxedSurnameMatchingTests(unittest.TestCase):
    def test_hyphenated_surname_matches_single_component(self) -> None:
        match = get_relaxed_lastname_match("Ana Barrios", "Ana Barrios-Ramos")
        self.assertEqual(match["distance"], 0)
        self.assertEqual(match["llm_surname"].casefold(), "barrios")
        self.assertEqual(match["gt_surname"].casefold(), "barrios")

    def test_compound_surname_matches_second_to_last_token(self) -> None:
        match = get_relaxed_lastname_match("Grecia Ocando", "Grecia Ocando Tiniacos")
        self.assertEqual(match["distance"], 0)
        self.assertEqual(match["llm_surname"].casefold(), "ocando")
        self.assertEqual(match["gt_surname"].casefold(), "ocando")

    def test_candidate_generation_includes_hyphen_variants(self) -> None:
        candidates = [item.casefold() for item in get_surname_candidates("Ana Barrios-Ramos")]
        self.assertIn("barrios-ramos", candidates)
        self.assertIn("barrios", candidates)
        self.assertIn("ramos", candidates)
        self.assertIn("barriosramos", candidates)


if __name__ == "__main__":
    unittest.main()
