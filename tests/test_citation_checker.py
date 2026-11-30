import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from answer.citation_checker import Claim, check, split_claims  # noqa: E402

SOURCES = ["TCK m. 81", "TCK m. 82", "TBK m. 342"]


class CitationCheckerTest(unittest.TestCase):
    def test_good_answer(self):
        r = check("Kasten öldürmenin cezası müebbet hapistir. [TCK m. 81] "
                  "Nitelikli hallerde ağırlaştırılmış müebbettir. [TCK m. 82]", SOURCES)
        self.assertTrue(r.ok, r)
        self.assertEqual(r.cited, ["TCK m. 81", "TCK m. 82"])

    def test_citation_before_period_and_multiple(self):
        r = check("Güvence üç aylık kirayı aşamaz [TBK m. 342][TCK m. 81].", SOURCES)
        self.assertTrue(r.ok, r)

    def test_invented_citation(self):
        r = check("Cezası müebbettir. [TCK m. 83]", SOURCES)
        self.assertFalse(r.ok)
        self.assertEqual(r.invalid, ["TCK m. 83"])

    def test_sentence_without_citation_at_end(self):
        r = check("Cezası müebbettir. [TCK m. 81] Bu nedenle çok ağır bir suçtur.", SOURCES)
        self.assertEqual(r.uncited, ["Bu nedenle çok ağır bir suçtur."])

    def test_two_sentences_one_citation(self):
        r = check("Cezası müebbettir. Hâkim indirim yapamaz. [TCK m. 81]", SOURCES)
        self.assertEqual(r.uncited, ["Cezası müebbettir."])

    def test_abbreviation_m_is_not_sentence_end(self):
        r = check("TCK m. 81 uyarınca cezası müebbettir. [TCK m. 81]", SOURCES)
        self.assertTrue(r.ok, r)

    def test_ordinal_number_is_not_sentence_end(self):
        # anayasa-01, 2026-11-29: "26." was read as a sentence end -> false refusal
        r = check("İfade özgürlüğü, Anayasa'nın 26. maddesinde düzenlenmiştir. [TCK m. 81]", SOURCES)
        self.assertTrue(r.ok, r)

    def test_number_at_real_sentence_end_still_splits(self):
        r = check("Dava açma süresi en az 30. Bu kesin bir kuraldır. [TCK m. 81]", SOURCES)
        self.assertEqual(r.uncited, ["Dava açma süresi en az 30."])

    def test_list_with_lead_in(self):
        answer = ("Nitelikli haller şunlardır:\n"
                  "a) Tasarlayarak öldürme [TCK m. 82]\n"
                  "b) Canavarca hisle öldürme [TCK m. 82]")
        self.assertTrue(check(answer, SOURCES).ok)

    def test_list_item_without_citation(self):
        answer = ("Nitelikli haller şunlardır:\n"
                  "a) Tasarlayarak öldürme [TCK m. 82]\n"
                  "b) Canavarca hisle öldürme")
        self.assertEqual(check(answer, SOURCES).uncited, ["b) Canavarca hisle öldürme"])

    def test_no_citations_at_all(self):
        r = check("Kasten öldürmenin cezası müebbettir.", SOURCES)
        self.assertFalse(r.ok)
        self.assertIn("hiç kaynak", r.feedback())


class SplitClaimsTest(unittest.TestCase):
    def test_one_claim_per_citation(self):
        claims = split_claims("Cezası müebbettir. [TCK m. 81] "
                              "Nitelikli hali ağırlaştırılmıştır. [TCK m. 82]")
        self.assertEqual(claims, [Claim("Cezası müebbettir.", ["TCK m. 81"]),
                                  Claim("Nitelikli hali ağırlaştırılmıştır.", ["TCK m. 82"])])

    def test_adjacent_citations_join_one_claim(self):
        claims = split_claims("Güvence üç aylık kirayı aşamaz [TBK m. 342][TCK m. 81].")
        self.assertEqual(claims, [Claim("Güvence üç aylık kirayı aşamaz",
                                        ["TBK m. 342", "TCK m. 81"])])

    def test_period_after_citation_not_part_of_next_claim(self):
        claims = split_claims("A kuralı geçerlidir [TCK m. 81]. B kuralı da geçerlidir [TCK m. 82].")
        self.assertEqual([c.text for c in claims], ["A kuralı geçerlidir", "B kuralı da geçerlidir"])

    def test_list_items(self):
        claims = split_claims("Nitelikli haller şunlardır:\n"
                              "a) Tasarlayarak öldürme [TCK m. 82]\n"
                              "b) Canavarca hisle öldürme [TCK m. 82]")
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[1].text, "b) Canavarca hisle öldürme")


if __name__ == "__main__":
    unittest.main()
