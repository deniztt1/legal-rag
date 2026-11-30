"""The laws this project covers. kanun_no is the official number on mevzuat.gov.tr."""

LAWS = [
    {"code": "ANAYASA", "name": "Türkiye Cumhuriyeti Anayasası", "kanun_no": "2709"},
    {"code": "TMK", "name": "Türk Medeni Kanunu", "kanun_no": "4721"},
    {"code": "TBK", "name": "Türk Borçlar Kanunu", "kanun_no": "6098"},
    {"code": "TCK", "name": "Türk Ceza Kanunu", "kanun_no": "5237"},
    {"code": "CMK", "name": "Ceza Muhakemesi Kanunu", "kanun_no": "5271"},
    {"code": "HMK", "name": "Hukuk Muhakemeleri Kanunu", "kanun_no": "6100"},
    {"code": "İYUK", "name": "İdari Yargılama Usulü Kanunu", "kanun_no": "2577"},
]


def page_url(kanun_no: str) -> str:
    """Public page people can open (stored as the source in the database)."""
    return f"https://www.mevzuat.gov.tr/mevzuat?MevzuatNo={kanun_no}&MevzuatTur=1&MevzuatTertip=5"


def text_url(kanun_no: str) -> str:
    """The HTML with the law text itself (what the public page shows inside)."""
    return (
        "https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe"
        f"?MevzuatTur=1&MevzuatNo={kanun_no}&MevzuatTertip=5"
    )
