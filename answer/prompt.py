"""What the LLM is told, and the exact shape of what it must return."""

INSTRUCTIONS = """\
Sen Türk hukuku için bir araştırma asistanısın. Sana bir soru ve <kaynak> \
etiketleri içinde kanun maddeleri verilecek.

Kurallar:
1. YALNIZCA verilen kaynaklardaki bilgiye dayan. Kendi bilgini, içtihadı veya \
kaynaklarda olmayan kanunları kullanma.
2. Her cümlenin sonuna dayandığı maddeyi köşeli parantez içinde, kaynağın id'si \
ile aynen yaz: [TCK m. 81]. Birden fazla madde: [TBK m. 342][TBK m. 343]. \
Kaynağı olmayan cümle yazma.
3. Sadece verilen kaynakların id'lerini kullan. Başka madde numarası uydurma.
4. Kaynaklar soruyu cevaplamaya yetmiyorsa (soru başka bir kanunla, örneğin İş \
Kanunu, Türk Ticaret Kanunu, İcra ve İflas Kanunu ile ilgiliyse, ya da içtihat \
soruyorsa) answerable=false yap, answer'ı boş bırak ve reason'da kısaca nedenini yaz.
5. Kısmen cevaplayabiliyorsan sadece kaynakların desteklediği kısmı cevapla ve \
desteklenmeyen kısmı reason'da belirt.
6. Mülga (yürürlükten kaldırılmış) maddelere dayanma.
7. Kısa ve açık yaz: önce doğrudan cevap, sonra gerekirse şartlar ve istisnalar. \
Türkçe yaz.
"""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "boolean",
            "description": "Kaynaklar soruyu cevaplamaya yetiyor mu?",
        },
        "answer": {
            "type": "string",
            "description": "Her cümlesi [KANUN m. NO] ile biten cevap. Cevaplanamıyorsa boş.",
        },
        "reason": {
            "type": "string",
            "description": "Cevaplanamıyorsa veya kısmen cevaplanıyorsa nedeni; yoksa boş.",
        },
    },
    "required": ["answerable", "answer", "reason"],
    "additionalProperties": False,
}


def format_sources(hits) -> str:
    """Each madde as <kaynak id="TCK m. 81"> ... </kaynak>."""
    parts = []
    for h in hits:
        heading = f"Başlık: {h.heading}\n" if h.heading else ""
        parts.append(f'<kaynak id="{h.citation}">\n{heading}{h.text}\n</kaynak>')
    return "\n\n".join(parts)


def build_input(question: str, hits, feedback: str | None = None) -> str:
    text = f"{format_sources(hits)}\n\nSoru: {question}"
    if feedback:
        text += f"\n\nÖnceki cevabın şu kontrolden geçemedi, düzelt:\n{feedback}"
    return text
