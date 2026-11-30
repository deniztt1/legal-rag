import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search.hybrid import RRF_K, find_citations, rrf  # noqa: E402
from search.retrieve import Hit  # noqa: E402


def hit(i):
    return Hit(i, f"X m. {i}", None, "", 0.0)


class FindCitationsTest(unittest.TestCase):
    def test_forms(self):
        cases = {
            "TCK 81": [("TCK", "81")],
            "TBK m. 342 ne diyor?": [("TBK", "342")],
            "TCK'nın 81. maddesi": [("TCK", "81")],
            "Medeni Kanun 166. madde": [("TMK", "166")],
            "HMK md. 119 ve CMK 100": [("HMK", "119"), ("CMK", "100")],
            "TCK 123/A": [("TCK", "123/A")],
            "İYUK 7": [("İYUK", "7")],
        }
        for q, expected in cases.items():
            self.assertEqual(find_citations(q), expected, q)

    def test_no_citation(self):
        self.assertEqual(find_citations("Kiracı kaç aylık depozito verir?"), [])
        self.assertEqual(find_citations("18 yaşında ergin olunur mu?"), [])
        self.assertEqual(find_citations("Kirayı her ay 5000 lira ödüyorum"), [])


class RrfTest(unittest.TestCase):
    def test_in_both_lists_beats_first_in_one(self):
        # 2 is 2nd in both lists; 1 is 1st in only one list
        fused = rrf([[hit(1), hit(2)], [hit(3), hit(2)]])
        self.assertEqual(fused[0].article_id, 2)
        self.assertAlmostEqual(fused[0].score, 2 / (RRF_K + 2))


if __name__ == "__main__":
    unittest.main()
