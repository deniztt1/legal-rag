import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ingest"))
from parse_law import parse  # noqa: E402

SAMPLE = """
TÜRK MEDENİ KANUNU
BAŞLANGIÇ
A. Hukukun uygulanması ve kaynakları
Madde 1- Kanun, sözüyle ve özüyle değindiği bütün konularda uygulanır.[12]
Kanunda uygulanabilir bir hüküm yoksa hâkim, örf ve âdet hukukuna göre karar verir.
B. Hukukî ilişkilerin içeriği
I. Dürüst davranma[3]
Madde 2- Herkes, haklarını kullanırken ve borçlarını yerine getirirken dürüstlük kurallarına uymak zorundadır.
BİRİNCİ KİTAP
KİŞİLER HUKUKU
BİRİNCİ KISIM
GERÇEK KİŞİLER
Madde 5/A – (Mülga: 1/1/2020-1234/1 md.)
Geçici Madde 1- Bu Kanunun yürürlüğe girmesinden önceki olaylara önceki hükümler uygulanır.
22/11/2001 TARİHLİ VE 4721 SAYILI KANUNA İŞLENEMEYEN HÜKÜMLER
1- 2/1/2003 tarihli ve 4778 sayılı Kanunun hükmüdür:
Madde 36 - Başka bir kanunun maddesi.
"""


class ParseLawTest(unittest.TestCase):
    def setUp(self):
        self.maddeler = parse(SAMPLE)

    def test_finds_every_madde_in_order(self):
        self.assertEqual(
            [m.madde_no for m in self.maddeler], ["1", "2", "5/A", "Geçici 1"]
        )
        self.assertEqual([m.position for m in self.maddeler], [1, 2, 3, 4])

    def test_heading_is_taken_from_line_before_madde(self):
        self.assertEqual(self.maddeler[0].heading, "A. Hukukun uygulanması ve kaynakları")
        self.assertEqual(
            self.maddeler[1].heading,
            "B. Hukukî ilişkilerin içeriği > I. Dürüst davranma",
        )

    def test_all_caps_title_is_not_a_heading(self):
        self.assertIsNone(self.maddeler[2].heading)  # 'GERÇEK KİŞİLER' above it

    def test_heading_is_not_left_in_previous_madde_text(self):
        self.assertNotIn("Dürüst davranma", self.maddeler[0].text)
        self.assertNotIn("Hukukî ilişkilerin", self.maddeler[0].text)

    def test_stops_at_appendix_of_other_laws(self):
        self.assertEqual(self.maddeler[-1].madde_no, "Geçici 1")
        self.assertNotIn("İŞLENEMEYEN", self.maddeler[-1].text)

    def test_footnote_markers_removed(self):
        self.assertNotIn("[12]", self.maddeler[0].text)

    def test_multiline_text_is_kept(self):
        self.assertIn("örf ve âdet hukukuna", self.maddeler[0].text)

    def test_section_path(self):
        self.assertEqual(self.maddeler[0].section_path, "")
        self.assertEqual(
            self.maddeler[2].section_path,
            "BİRİNCİ KİTAP: KİŞİLER HUKUKU > BİRİNCİ KISIM: GERÇEK KİŞİLER",
        )

    def test_section_titles_not_in_madde_text(self):
        self.assertNotIn("KİŞİLER HUKUKU", self.maddeler[1].text)
        self.assertNotIn("GERÇEK KİŞİLER", self.maddeler[1].text)

    def test_repealed(self):
        self.assertTrue(self.maddeler[2].is_repealed)
        self.assertFalse(self.maddeler[0].is_repealed)


class SourceTyposTest(unittest.TestCase):
    """Real formatting quirks found in TBK, TCK on mevzuat.gov.tr."""

    def test_dot_before_dash(self):  # TCK m. 61
        self.assertEqual(parse("MADDE 61. - (1) Hakim, somut olayda;")[0].madde_no, "61")

    def test_missing_dash(self):  # TBK m. 428
        m = parse("MADDE 428 İşyerinin tamamı devredildiğinde.")[0]
        self.assertEqual((m.madde_no, m.text), ("428", "İşyerinin tamamı devredildiğinde."))

    def test_heading_with_colon(self):  # İYUK, Anayasa
        m = parse("Kapsam ve nitelik:\nMadde 1 – 1. Metin.")[0]
        self.assertEqual(m.heading, "Kapsam ve nitelik")

    def test_removed_marker_between_heading_and_madde(self):  # Anayasa m. 98
        ms = parse("Madde 97 – Metin.\nIV. Denetim yolları\n(…)[46]\nMadde 98 – Metin.")
        self.assertEqual(ms[1].heading, "IV. Denetim yolları")
        ms = parse("Madde 118 – Metin.\nIX. Olağanüstü yönetim\n(…) [65]\nMadde 119 – Metin.")
        self.assertEqual((ms[0].text, ms[1].heading), ("Metin.", "IX. Olağanüstü yönetim"))
        self.assertEqual(ms[0].text, "Metin.")

    def test_title_case_section_name(self):  # TBK, TCK, CMK, HMK
        ms = parse(
            "MADDE 82- (1) Metin.\nİKİNCİ BÖLÜM\nBorç İlişkisinin Hükümleri\n"
            "Kanunun uygulanması\nMADDE 83- (1) Metin."
        )
        self.assertEqual(ms[0].text, "(1) Metin.")
        self.assertEqual(ms[1].section_path, "İKİNCİ BÖLÜM: Borç İlişkisinin Hükümleri")
        self.assertEqual(ms[1].heading, "Kanunun uygulanması")

    def test_only_first_line_is_section_name(self):  # TCK m. 37, TMK m. 56
        ms = parse("DÖRDÜNCÜ BÖLÜM\nSuça İştirak\nFaillik\nMadde 37- (1) Metin.")
        self.assertEqual(ms[0].section_path, "DÖRDÜNCÜ BÖLÜM: Suça İştirak")
        self.assertEqual(ms[0].heading, "Faillik")
        ms = parse("İKİNCİ BÖLÜM\nDERNEKLER\nA. Kuruluşu\nI. Tanımı\nMadde 56- Metin.")
        self.assertEqual(ms[0].section_path, "İKİNCİ BÖLÜM: DERNEKLER")
        self.assertEqual(ms[0].heading, "A. Kuruluşu > I. Tanımı")

    def test_two_line_section_name(self):  # CMK before m. 244
        ms = parse("MADDE 243- (1) Metin.\nBİRİNCİ KISIM\nGaiplerin Yargılanması ve\n"
                   "Kovuşturmada Temsili\nGaibin tanımı\nMADDE 244- (1) Metin.")
        self.assertEqual(ms[0].text, "(1) Metin.")
        self.assertEqual(ms[1].section_path,
                         "BİRİNCİ KISIM: Gaiplerin Yargılanması ve Kovuşturmada Temsili")
        self.assertEqual(ms[1].heading, "Gaibin tanımı")

    def test_unnamed_section_gives_line_back_as_heading(self):
        ms = parse("BİRİNCİ BÖLÜM\nAmaç Ve Kapsam\nMADDE 1- (1) Metin.")
        self.assertEqual(ms[0].section_path, "BİRİNCİ BÖLÜM")
        self.assertEqual(ms[0].heading, "Amaç Ve Kapsam")

    def test_sentence_with_footnote_is_not_a_heading(self):  # TCK m. 86 -> 87
        ms = parse("Madde 86- e) Silahla,\nİşlenmesi halinde ceza artırılır.[57]\n"
                   "Neticesi sebebiyle ağırlaşmış yaralama\nMadde 87- (1) Metin.")
        self.assertEqual(ms[1].heading, "Neticesi sebebiyle ağırlaşmış yaralama")
        self.assertTrue(ms[0].text.endswith("ceza artırılır."))

    def test_unbracketed_footnote_removed(self):  # TCK m. 50
        self.assertEqual(parse("MADDE 50- (1) Tedbir değiştirilir.10")[0].text,
                         "(1) Tedbir değiştirilir.")

    def test_footnote_stuck_to_heading_word(self):  # TBK m. 342
        m = parse("D. Kiracının güvence vermesi2\nMADDE 342- (1) Metin 2 nci fıkra.")[0]
        self.assertEqual(m.heading, "D. Kiracının güvence vermesi")
        self.assertEqual(m.text, "(1) Metin 2 nci fıkra.")

    def test_uppercase_gecici_number(self):  # TBK, HMK
        self.assertEqual(parse("GEÇİCİ MADDE 1- (1) Metin.")[0].madde_no, "Geçici 1")

    def test_reference_in_text_is_not_a_madde(self):
        self.assertEqual(len(parse("Madde 1- Metin\nmadde 5 hükmü saklıdır.")), 1)


class HtmlToTextTest(unittest.TestCase):
    def test_pre_tags_and_soft_hyphens(self):  # HMK uses <pre>, TBK m. 464 soft hyphen
        from html_to_text import html_to_text
        html = "<pre><b>Başlık</b></pre><pre><b>MADDE 132­- </b>(1) Metin</pre>"
        self.assertEqual(html_to_text(html), "Başlık\nMADDE 132- (1) Metin\n")


if __name__ == "__main__":
    unittest.main()
