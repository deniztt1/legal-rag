"""Tests for the scanned-book pipeline: column detection (ocr_to_text) and the
question splitter (parse_ocr_bank). Sample text is made up, not from a book."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from ocr_to_text import columns, page_text  # noqa: E402
from parse_ocr_bank import ANSWER_RE, parse  # noqa: E402


def line(t, x, y, r, h=30):
    return {"t": t, "x": x, "y": y, "r": r, "b": y + h}


class ColumnsTest(unittest.TestCase):
    W = 2000

    def test_one_column(self):
        lines = [line("uzun bir satır", 200, 100 + 40 * i, 1800) for i in range(20)]
        self.assertEqual(len(columns(lines, self.W)), 1)

    def test_two_columns_read_left_then_right(self):
        left = [line(f"sol {i}", 150, 100 + 40 * i, 950) for i in range(20)]
        right = [line(f"sağ {i}", 1050, 100 + 40 * i, 1850) for i in range(20)]
        # OCR returns them mixed, row by row
        mixed = [l for pair in zip(left, right) for l in pair]
        self.assertEqual(len(columns(mixed, self.W)), 2)
        text = page_text({"w": self.W, "lines": mixed}).splitlines()
        self.assertEqual(text[:2], ["sol 0", "sol 1"])
        self.assertEqual(text[20], "sağ 0")

    def test_number_margin_is_not_a_column(self):
        nums = [line(f"{i}.", 120, 100 + 200 * i, 170) for i in range(5)]
        body = [line("metin", 260, 100 + 40 * i, 1850) for i in range(25)]
        self.assertEqual(len(columns(nums + body, self.W)), 1)

    def test_options_on_one_row_read_left_to_right(self):
        body = [line("uzun bir satır", 200, 200 + 40 * i, 1800) for i in range(15)]
        page = {"w": self.W, "lines": [
            line("B) ikinci", 1000, 103, 1300),   # a few px lower, returned first
            line("A) birinci", 200, 100, 500)] + body}
        self.assertEqual(page_text(page).splitlines()[0], "A) birinci B) ikinci")


SAMPLE = """=====PAGE 1=====
2014 Adli Hakimlik (Orijinal soru)
7. Aşağıdakilerden hangisi örnek bir soru kökü-
dür?
A) Birinci B) İkinci
C) Üçüncü D) Dördüncü
E) Beşinci
Çözüm: Açıklama metni (HMK 1.md) burada yer alır. Cevap Eldir.
=====PAGE 2=====
2024 Eylül Hukuk Mesleklerine Giriş Sınavı (Orijinal soru)
8. Sınav sorusu mu?
A) a1 B) b1 C) c1 D) d1 E) e1
Çözüm: Bu soru testte var, eğitime girmemeli. Cevap A'dır.
9, Seçenekleri eksik soru?
A) a1 B) b1 D) d1 E) e1
Çözüm: B şıkkı OCR'da kayboldu. Cevap B'dir.
10. Açıklaması kutuda olan soru?
A) a2 B) b2 C) c2 D) d2
E) e2
kutudaki açıklama, Çözüm etiketi olmadan başlıyor ve yeterince uzun. Cevap C'dir. 3
"""


class ParseTest(unittest.TestCase):
    def setUp(self):
        self.qs, self.stats = parse(SAMPLE, "test")

    def test_question_fields(self):
        q = self.qs[0]
        self.assertEqual(q["no"], 7)
        self.assertEqual(q["stem"], "Aşağıdakilerden hangisi örnek bir soru köküdür?")
        self.assertEqual(q["options"]["B"], "İkinci")
        self.assertEqual(q["options"]["E"], "Beşinci")
        self.assertEqual(q["answer"], "E")           # "Eldir" = E'dir misread
        self.assertIn("HMK 1.md", q["explanation"])
        self.assertIn("Adli Hakimlik", q["source"])

    def test_test_exam_questions_are_dropped(self):
        self.assertNotIn(8, [q["no"] for q in self.qs])
        self.assertEqual(self.stats["dropped (from an ÖSYM test exam)"], 1)

    def test_missing_option_is_skipped_not_guessed(self):
        self.assertNotIn(9, [q["no"] for q in self.qs])

    def test_explanation_without_cozum_label(self):
        q = next(q for q in self.qs if q["no"] == 10)
        self.assertEqual(q["options"]["E"], "e2")
        self.assertTrue(q["explanation"].startswith("kutudaki açıklama"))
        self.assertEqual(q["answer"], "C")           # trailing stray "3" ignored

    def test_answer_forms(self):
        for s, want in [("... Cevap B'dir.", "B"), ("Cevap: C", "C"), ("Cevap D’dir. 10", "D"),
                        ("Cevap Atır.", "A"), ("Cevap, C'dir.", "C"), ("CD Cevap, Didir.", "D")]:
            self.assertEqual(ANSWER_RE.search(s).group(1), want, s)
        self.assertIsNone(ANSWER_RE.search("cevap dilekçesi verilir"))


if __name__ == "__main__":
    unittest.main()
