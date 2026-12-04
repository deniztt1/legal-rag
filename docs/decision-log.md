# Decision log

Each decision: what we chose, what else we considered, and why.

## 2026-11-28: Separate project
Fully separate from the Hukuki Zeka (HMGS) app: own repo, database and keys.
**Why:** different product and purpose; avoids mixing data or credentials.

## 2026-11-28: One chunk per madde
Alternatives: fixed-size chunks (e.g. 500 tokens), paragraph (fıkra) chunks.
**Why:** a madde is the unit lawyers cite, so every retrieved chunk maps to
exactly one citation. Very long maddeler may be revisited later.

## 2026-11-28: Exam questions stay private
ÖSYM questions are copyrighted. They live in `evals/private/` (git-ignored) or
a separate private repo; only aggregate scores are published.
Public evals are written for this project and verified by hand.

## 2026-11-28: Embedding size 1024
Both candidate models (bge-m3, multilingual-e5-large) output 1024 dims, so the
schema does not decide the model yet. **Open:** which model (to be decided by eval).

## 2026-11-28: Source format = mevzuat.gov.tr HTML
The law page (Word-exported HTML) is converted to text, one line per paragraph
(`ingest/html_to_text.py`). The PDF was also available but loses structure.
Parsing stops at the appendices mevzuat adds after the law ("…KANUNA
İŞLENEMEYEN HÜKÜMLER", amendment-date table): they are other laws' provisions.
Footnote markers like `[50]` are removed.
**Check on TMK:** 1030 madde + Geçici 1 = 1031, none missing or duplicated.

## 2026-11-28: Database = Neon
Alternative: Supabase. **Why:** plain Postgres + pgvector is all we need, and a
different provider keeps this project clearly apart from Hukuki Zeka.

## 2026-11-28: All 7 laws loaded (3119 madde)
| Law | Maddeler | of which Geçici/Ek/"A" | Mülga |
|---|---|---|---|
| Anayasa | 198 | 21 | 25 |
| TMK | 1031 | 1 | 11 |
| TBK | 651 | 2 | 0 |
| TCK | 349 | 4 | 3 |
| CMK | 349 | 14 | 1 |
| HMK | 459 | 7 | 1 |
| İYUK | 82 | 17 | 2 |
Check per law: no gaps in plain numbers 1..last, no duplicates.

Every law on mevzuat.gov.tr is formatted a little differently. Rules the
parser needed, each covered by a test in `tests/test_parse_law.py`:
- Madde line typos: `MADDE 61. -` (dot), `MADDE 428 İşyerinin` (no dash),
  invisible soft hyphens. HMK uses `<pre>` instead of `<p>`.
- Headings may end with ":" (İYUK, Anayasa) and may be long (TCK m. 191).
- `(…)` between a heading and its madde = removed text; skipped (Anayasa m. 98).
- Section names: the line right under "İKİNCİ BÖLÜM" is the section's name,
  ALL-CAPS (TMK) or Title Case (TBK, TCK, CMK, HMK). Only one line, unless it
  clearly continues (ends with "ve", ","). The lines after it are madde headings.
- Footnotes `[50]` and `değiştirilir.10` are removed from each line *before*
  any other check (otherwise a sentence ending in a footnote looks like a heading).
- `str.capitalize()` breaks Turkish İ ("GEÇİCİ" → "Geçi̇ci̇"), so it's mapped by hand.

**Known keyword-search misses** (motivation for vector search, to be measured):
"ifade özgürlüğü" finds nothing (Anayasa m. 26 says "hürriyeti");
"iptal davası açma süresi" misses İYUK m. 7; "kasten öldürme" ranks TCK m. 81 below m. 77.

## 2026-11-28: Embeddings = bge-m3, on the local GPU
Alternatives: multilingual-e5-large; an embedding API. **Why:** strong on
Turkish, handles long maddeler; running locally is free and is required for
fine-tuning later. RTX 4060 (8 GB), fp16: all 3119 maddeler in 61 s.
- The model reads `"<LAW> m. <no> – <heading>\n<text>"`, so law names and
  headings count for meaning too. Vectors are normalized; search = cosine.
- `embed.py` only fills missing embeddings. `load_db.py` clears an embedding
  when its text **or heading** changes, so law updates re-embed only what changed.
- Mülga maddeler are excluded from search results.

**First comparison (by hand, not yet an eval):**
| Question | Keyword top result | Vector top result |
|---|---|---|
| ifade özgürlüğü | nothing | Anayasa m. 26 ✓ |
| kasten öldürme | TCK m. 77 | TCK m. 81 ✓ |
| kiracı depozitoyu ne zaman geri alır | nothing | TBK m. 342 ✓ |
| iptal davası açma süresi | Anayasa m. 151 | Anayasa m. 151 (İYUK m. 7 4th) |
| nafaka | TMK m. 330 ✓ | TMK m. 365 |
| TCK 81 | nothing | TCK m. 81, by 0.002 (luck) |
Lessons: vectors win on synonyms and plain-language questions; keywords win
on exact legal terms; neither handles citations like "TCK 81" → direct
citation lookup + hybrid search next. Real numbers come from the eval set.

## 2026-11-28: First retrieval eval (35 questions, drafted by Claude, NOT yet verified)
31 with an expected madde (13 plain-language, 16 legal-term, 2 citation) + 4
that should be refused (İş Kanunu, TTK, İİK, içtihat). `evals/run_retrieval.py`.

| Method | hit@1 | hit@5 | MRR |
|---|---|---|---|
| Keyword (OR) | 26% | 58% | 0.38 |
| Vector (bge-m3) | 68% | 94% | 0.79 |

- Keyword search first used AND (every word must match): 3% hit@5, because
  question words like "nelerdir" are never in a madde. Switched to OR + ts_rank.
- Keyword still beats vector on some (anayasa-03: rank 1 vs 5) → hybrid.
- Both miss İYUK m. 7 (iyuk-01) → failure analysis.
- **Refusal cannot be a score threshold:** out-of-scope questions get vector
  scores 0.47–0.68, a correct citation hit ("TCK 81") only 0.41. The answer
  step (LLM + citation checker) must decide whether the sources support an answer.

## 2026-11-28: Eval questions checked by Claude, not yet by a person
The user could not review all 35. Claude checked each expected madde against
its full text (the rule the question asks about is in that madde) and the 4
refusal questions against the scope. Marked `"checked_by": "claude"`; change to
`"human"` for any question a person confirms. State this honestly when reporting.

## 2026-11-28: Main search = vector + citation lookup (hybrid measured, not used)
Reciprocal Rank Fusion: score = Σ weight / (60 + rank). Weight sweep for keyword:
| keyword weight | hit@1 | hit@5 | MRR |
|---|---|---|---|
| 1.0 | 45% | 77% | 0.61 |
| 0.5 | 58% | 84% | 0.69 |
| 0.2 | 65% | 90% | 0.73 |
| 0.0 (vector only) | 68% | 94% | 0.79 |
Keyword search only pulls good vector results down on this set, so
`KEYWORD_WEIGHT = 0`. Caveat: 31 questions is small and the weight was chosen
on the same set it was measured on; re-measure on a larger / held-out set.
Citation lookup ("TCK 81", "Medeni Kanun 166. madde") puts the named madde
first: vector search found TCK m. 81 for "TCK 81" only by a 0.002 margin.

**Failure analysis, iyuk-01** ("iptal davası kaç gün içinde açılır" → İYUK m. 7,
rank 11): the question's words ("kaç gün") differ from the law's ("dava açma
süresi … altmış gün"), and İYUK m. 10/11/13 are about time limits too. With
the legal term in the question it ranks 1st. Candidate fixes: reranker over
the top 20, or let the LLM rewrite the question into legal terms first.

## 2026-11-28: Answer step = OpenAI gpt-6.1-terra, strict citations, checker, 1 retry
Alternatives: Claude (Anthropic); cheaper gpt-6-luna; stronger gpt-6.1-sol.
**Why:** user already has an OpenAI account; Terra is mid-priced. The provider
is one setting (`LLM_PROVIDER`, `LLM_MODEL`), so others can be compared later.
- Structured output (JSON schema, strict): `{answerable, answer, reason}`.
- Every sentence must end with `[LAW m. NO]`, using only the given source ids.
- `answer/citation_checker.py` (plain code): every citation must be one of the
  8 sources; every sentence must have a citation. On failure the problems go
  back to the model once; if it still fails, the user gets a refusal.
  **Why refuse:** in law, a wrong citation is worse than no answer.
- Known gap: the checker proves a cited madde was *given*, not that it *says*
  what the sentence claims → faithfulness eval is a next step.

**First answer eval (35 questions, gpt-6.1-terra):**
| Metric | Result |
|---|---|
| Cites the expected madde | 30/31 (97%) |
| Correctly refuses out-of-scope | 4/4 (100%) |
| Invented citations shown to user | 0 |
| Retried after checker feedback | 2/35, both fixed |
| Tokens per question | ~3,000 in / ~190 out |
| Cost | $0.14 for 35 → ~$0.004 per question |
| Time | 3.3 s per question |
The miss is iyuk-01 again: İYUK m. 7 not in the sources, and the model
refused instead of guessing (the intended behaviour).
Private-set results are written to `evals/private/results/` (git-ignored).

## 2026-11-29: Faithfulness eval = LLM-as-judge per claim, checked with planted errors
Alternatives: NLI model (Turkish NLI models are weak on legal text); word
overlap (misses paraphrase, passes copied-but-wrong claims); human-only
(the real ground truth, but too slow for every run).
**Why judge:** it reads paraphrases like a person would, costs ~$0.003 per
answer, and runs on every eval. It is an eval only, not part of the live
pipeline yet (it would double cost and time per question).
- `split_claims()` pairs each piece of text with the citations after it.
- The judge sees only the cited maddeler's full text, and must not use its own
  legal knowledge: true-but-not-in-the-madde counts as not supported.
- **Is the judge trustworthy?** Each answer's first claim is re-sent with the
  wrong madde (lowest-ranked unused source). The judge must reject it.

**First run (gpt-6.1-terra judging gpt-6.1-terra, 30 answers, 87 claims):**
| Metric | Result |
|---|---|
| Claims supported | 85/87 (98%) |
| Partial | 2 (tck-04: drops "hüküm verilmeden önce"; cmk-01: "var sayılabilir" stated as certain) |
| Unsupported | 0 |
| Answers with every claim supported | 28/30 (93%) |
| Planted errors caught | 30/30 (29 unsupported, 1 partial: HMK question given CMK m. 25, the criminal twin of the rule) |
| Cost | $0.08, 132 s |
Both partials look correct on reading the maddeler: the judge finds real
nuance, not noise. **Caveats:** same model judges its own answers (possible
leniency → re-run with a different JUDGE_MODEL); planted errors are easy
(unrelated madde), so 30/30 is an upper bound; human spot-check
(evals/results/faithfulness_review.md) not done yet.

## 2026-11-29: Fine-tuning data = labelled prep-book questions (private), not LLM-written
Alternatives: LLM writes ~3 questions per madde (easy, covers all 3,119,
publishable, but questions tend to copy the law's wording); madde headings
as queries (free, unrealistic).
**Why (user's call):** the book questions are human-written, exam-style and
already trusted; only the label (which madde) is missing, and a label is much
easier to check than a whole question. Limits: covers mostly popular maddeler;
books are licensed, so data and fine-tuned model stay local (`data/private/`,
`models/`, git-ignored) and the model is never published.

**Labelling = 3 signals, keep only when they agree** (`train/label_bank.py`):
1. text match (code): madde sharing the most 5-word pieces with question +
   correct option + explanation; needs >= 3 pieces and 1.5x the runner-up;
2. LLM names law + madde from memory, **no candidates shown** (so it can't
   copy signal 1 or our search);
3. if only the LLM found one: the LLM reads that madde's full text and must
   confirm it gives the correct answer ("verified").
Kept = agreed (1+2) or verified (2+3). LLM calls cached line by line.
| Book (text layer, no OCR) | Questions | Agreed | Verified | Kept | Maddeler |
|---|---|---|---|---|---|
| Hakimlik Akademisi Medeni Usul (HMK) | 240 | 149 | 39 | 188 | 125 |
| Hakimlik Akademisi Ceza Özel (TCK) | 132 | 92 | 24 | 116 | 68 |
| Hakimlik Akademisi İdari Yargılama (İYUK) | 190 | 73 | 40 | 113 | 40 |
`train/build_train_set.py` drops book questions that overlap >= 30% (5-word
pieces) with any test question: 1 dropped → **416 training pairs, 233 maddeler**.

## 2026-11-29: Private ÖSYM test set (real exam questions, never for training)
`evals/build_osym_test.py`: 342 OCR'd ÖSYM questions (HMGS 2024–2026, İYÖS
2025, KPSS 2026) name exactly one of our 7 laws. Same 3 signals; with no
explanation the text match finds little, so most labels are "verified".
OCR junk (answer-key page text) stripped; no answer letter → can't verify.
→ **223 labelled** (76 agreed, 147 verified), 119 left unlabelled.

**Baseline search (MAIN = vector + citation lookup, bge-m3 untuned):**
| Set | hit@1 | hit@5 | MRR |
|---|---|---|---|
| ÖSYM all (223) | 63% | 82% | 0.71 |
| ÖSYM "agreed" (76): wording close to the law | 83% | 93% | |
| ÖSYM "verified" (147): own wording | 52% | 76% | |
| by law: CMK 95%, TCK 92%, TMK 88%, ANAYASA 84%, TBK 77%, HMK 71%, İYUK 67% (hit@5) | | | |
| Book pairs HMK (149 agreed) | 64% | 85% | 0.73 |
The agreed/verified gap is the vocabulary gap fine-tuning should close (or,
partly, wrong "verified" labels: human check pending in
`evals/private/osym_review.md`). Caveat: labels by the same model family that
verifies them; agreed set is biased towards easy questions.

## 2026-11-29: First fine-tune of bge-m3: ÖSYM hit@5 82% → 88%
`train/finetune.py`: plain PyTorch loop (no Trainer: `datasets`/`accelerate`
not installed, and one readable file is easier to explain). Contrastive loss
(InfoNCE / multiple-negatives ranking): each question must score its own
madde above the other 31 in the batch (16 positives + 16 hard negatives).
Hard negative = one of the 3 highest-ranked wrong maddeler of the untuned
model (ranks 2–10); a madde that is another batch question's answer is
masked, not counted as wrong.
**Fits 8 GB:** embedding table + lower 12 of 24 layers frozen (152M of 568M
trainable), bf16 autocast, gradient checkpointing, maddeler cut to 512
tokens for training → peak 6.3 GB, 75 s/epoch.
Settings: lr 1e-5, warmup 10%, temperature 0.05, batch 16, 3 epochs, best
epoch by dev MRR (15% of book pairs held out; ÖSYM never used for choices).
| Epoch | loss | dev hit@1 | dev hit@5 | dev MRR |
|---|---|---|---|---|
| 0 (untuned) | | 48% | 77% | 0.61 |
| 1 | 0.72 | 61% | 81% | 0.70 |
| **2 (kept)** | 0.40 | 61% | 84% | **0.72** |
| 3 | 0.27 | 60% | 84% | 0.70 (starts to overfit) |

**Test (evals/compare_models.py, vector only, production settings, run once):**
| Set | untuned hit@1 / hit@5 / MRR | fine-tuned |
|---|---|---|
| ÖSYM all (223) | 63% / 82% / 0.71 | **70% / 88% / 0.78** |
| ÖSYM own wording ("verified", 147) | 52% / 76% / 0.62 | 61% / 85% / 0.71 |
| ÖSYM law's wording ("agreed", 76) | 83% / 92% / 0.87 | 86% / 95% / 0.90 |
| Public 35 (31 scored) | 68% / 94% / 0.79 | 71% / 90% / 0.79 |
Per ÖSYM law (hit@5): İYUK 67→92, TBK 77→90, HMK 68→78, TCK 92→96,
CMK 95→100, ANAYASA 84→84, TMK 88→88. TBK/CMK/ANAYASA/TMK had no training
data, so the model learned exam-question style in general, not just the
trained maddeler. Per question: 56 better, 20 worse, 178 same.
**Regression:** bare citation "TCK 81" fell from rank 1 to outside top 10
(training had only long exam questions). Harmless in MAIN, whose citation
lookup handles such queries first, but a reason to keep that lookup.
iyuk-01 still missed by both models.
**Caveats:** one run, one seed; 416 pairs from 3 books; test labels not yet
human-checked. Not yet in production: DB embeddings are still the untuned
model's.

## 2026-11-29: Fixing what got worse; v1 goes live, v2 rejected
User: "we gotta fix the places got worse". Three things had dropped with v1
(vector only): bare "TCK 81" (1 → not in top 10), tbk-06 (3 → 5), tmk-04 (2 → 3).

**Try 1, v2 = v1 data + 591 code-made short pairs** (300 citation queries
"TCK 81" / "Türk Ceza Kanunu 81. madde", 291 unique madde headings; no pair
for any madde a test expects, so tests measure generalisation): short
queries fixed (TCK 81 → 1, tbk-06 → 1) but long questions got worse:
ÖSYM hit@5 88 → 82%, public "plain" 85 → 62%. 60% of the data was short
pairs, so the model over-learned matching titles/numbers. **Rejected.**
Lesson: data mix matters as much as data size.

**Measure what the user sees:** `evals/compare_models.py` now also scores
MAIN (citation lookup first, then vector). With v1 in MAIN:
| Set | untuned (MAIN) | v1 (MAIN) |
|---|---|---|
| Public 31 | 68% / 94% / 0.79 | **74% / 94% / 0.82** |
| ÖSYM 223 | 63% / 82% / 0.71 | **70% / 88% / 0.78** |
No group is worse; "TCK 81" is handled by the citation lookup. Per question:
56 better, 19 worse (1 fell out of the top 5: an OCR-garbled ÖSYM question;
18 small, mostly 1 → 2). Not chased one by one: that would be tuning on the
test. Fair fix = more training data (OCR the scanned books).
Note: ÖSYM has now been looked at for 3 model comparisons (base, v1, v2);
a fresh test (e.g. the next ÖSYM exam) would be the clean final check.

**v1 is live:** EMBED_MODEL in .env, `ingest/embed.py --all` (31 s).
Bug found while switching: MODEL_NAME was read at import time, before the
scripts' load_dotenv(), so scripts silently used the default model.
Fixed (search/embeddings.py loads .env itself) + guard: new table
`embedding_info` records the model that made the DB vectors; vector search
and partial re-embeds stop with a clear error on a mismatch.

**Citation checker bug (old, found in the end-to-end run):** "Anayasa'nın
26. maddesinde" was split at "26." → false "uncited sentence" → refusal
(anayasa-01; last run it barely passed on the retry). Ordinal dot followed by
a lowercase word no longer ends a sentence; 2 tests added (42 pass).
**End to end with v1 + fix:** 30/31 cite the expected madde, 4/4 refusals,
retries 2 → 1, checker refusals 0, $0.004/question. Only miss: iyuk-01.

## 2026-11-29: HTTP API (FastAPI)

`api/app.py`: `/health`, `/search` (no LLM, free), `/ask` (full pipeline).
Same `answer/pipeline.py` as `ask.py`: the API is a thin layer, no logic of its own.
- **Connection pool** (psycopg-pool, max 4) with a check before each use:
  Neon closes idle connections (seen in the long eval runs), the pool replaces
  dead ones instead of failing the request.
- **Model loaded at startup** + embedding-model guard at startup: a wrong
  EMBED_MODEL stops the server instead of giving bad results quietly.
- **Refusal = 200** with `refused: true` (the assistant working as designed);
  LLM API errors = 502; input limits (3–1000 chars, k ≤ 20) = 422.
- **Plain `def` endpoints**: embedding + LLM calls block; FastAPI runs them in
  threads.
- No login / rate limit yet: local + portfolio only. Needed before any public
  hosting (cost per /ask call). Decide at Hukuki Zeka integration.
Tests: `tests/test_api.py` (7, fakes for DB/model/LLM). Checked against the
real DB + OpenAI: TBK 342 for the depozito question, 1 LLM call, 3 s.
Note: curl in Git Bash on Windows mangles Turkish letters in the request
(ş → s); not an API bug. Test with /docs or Python.

## 2026-11-29: GitHub (private) + CI

Repo: private GitHub repo `legal-rag`. CI = `.github/workflows/tests.yml`:
unit tests on every push (CPU torch, no secrets). The planned "small eval in
CI" is NOT possible yet: evals need the fine-tuned model (licensed training
data → never uploaded), Neon and OpenAI keys. Evals stay local; their results
are committed in `evals/results/`. Revisit if the model gets hosted somewhere
private (Hukuki Zeka integration).

## 2026-12-02: Scanned prep books (OCR) → v3 model goes live

**Why:** v1's remaining small per-question drops were to be fixed with more
real data, not by tuning against the test set (see 2026-11-29).

**OCR pipeline** (all local, free): `train/ocr_books.py` renders pages
(PyMuPDF) and runs `train/ocr_windows.ps1`, the OCR engine built into Windows
(Turkish, 0.4 s/page; no install). `train/ocr_to_text.py` restores reading
order: per page it finds column gutters from the line boxes (1, 2 or 4
columns), treats narrow strips as number margins, and groups lines into
visual rows (options printed side by side). `train/parse_ocr_bank.py` splits
"N. stem / A)–E) / Çözüm: … Cevap X'dir" with OCR-tolerant patterns; a
question with a lost option letter is **skipped, not guessed**.

**Test-set protection, second layer:** questions whose source line names
HMGS, İdari Yargı Ön Sınavı or KPSS (the exams the private ÖSYM test set is
built from) are dropped at parse time (230), even before
`build_train_set.py`'s near-copy check (which then dropped only 4 more).

**First batch: SB-2026 series** (2,420 pages, 7 books, one per law; newer
edition of the Müessir books, same authors, so not both): 1,870 questions →
labelled with the same 3 signals ($3.35) → 1,288 pairs kept. Training set:
1,699 book pairs, 731 madde. `build_train_set.py` is now book-only by
default (the code-made pairs of the rejected v2 are opt-in: `--code-made`).

**v3 = v1 recipe, only more data.** Same settings, best epoch by dev MRR.
`evals/compare_models.py`, MAIN (citation lookup + vector):

| Set | v1 hit@1 | v1 hit@5 | v1 MRR | v3 hit@1 | v3 hit@5 | v3 MRR |
|---|---|---|---|---|---|---|
| public (31) | 74% | 94% | 0.82 | 81% | 94% | 0.88 |
| ÖSYM (223) | 70% | 88% | 0.78 | 72% | 90% | 0.79 |

By law (ÖSYM hit@5): no group worse; TBK hit@1 60→69%, HMK 54→61%.
ANAYASA and CMK hit@1 each lost 1 question. Per question: 29 better,
21 worse (mostly 1→2); 6 entered the top 5, 2 left it. tbk-06 5→1,
iyuk-01 not found→9. Modest but consistent → **user switched to v3.**
Live: `.env` EMBED_MODEL → models/bge-m3-legal-v3, all 3,119 maddeler
re-embedded (32 s), CI uses private HF repo `DNZ1105/bge-m3-legal-v3`
(v1 kept on HF as fallback). Local check: MAIN hit@5 94%.
Caveat: ÖSYM has now been used for 4 comparisons; a fresh exam is the
clean final check.

## 2026-12-02: Baseline: the same LLM with no search ("closed book")

`evals/run_closed_book.py`: same model, same answer format, no maddeler
given. Public set: cites the expected madde 31/31 (with search: 30/31),
0 invented madde numbers, 4/4 refusals. **Honest reading:** the public
questions are about famous maddeler the model knows by heart, so they cannot
show what search adds. Next: closed book on the 223 ÖSYM questions (less
famous maddeler) and the faithfulness judge on both (with search:
83/86 claims supported, 3 partial, 0 unsupported).

**Results, same day.** Faithfulness judge on the public answers: closed book
55/64 claims supported (86%), 7 partial, 2 unsupported, 23/31 answers fully
supported; with search 83/86 (97%), 3 partial, 0 unsupported, 27/30. The 2
unsupported closed-book claims: TCK 141/2 "energy is a movable thing", a
paragraph **repealed in 2012** (6352 s. K.), stated as current law; and
"karşı davaya karşı dava açılamaz" cited to HMK 134 (it is HMK 132/3).
ÖSYM (223): cites the expected madde, closed book 206 (92%), with search
202 (91%): about equal. Per question: both right 191, only closed book 15
(search refused 10 of them; the expected madde was in the 8 sources for
only 2 → search misses), only search 11, both wrong 6.
**Reading:** this LLM already knows *which* article; what search adds is
that the claims match the *current text* (faithfulness, repealed law), and
that its failures are refusals, not confident wrong answers. Weak spot to
work on: the ~13 ÖSYM questions where the right madde was not retrieved.

## 2026-12-03: Faithfulness judge on the 223 ÖSYM questions (with search vs closed book)

Same judge (gpt-6.1-terra) as on the public set; refusals have no claims, so
they are skipped. `run_faithfulness.py` now saves progress and resumes (the
first run stopped on an OpenAI 429, no credits). `evals/compare_faithfulness.py`
compares two runs on the questions both answered. Cost $0.93 total.

| ÖSYM, shared 205 questions | With search | Closed book |
|---|---|---|
| Claims supported | 290/316 (92%) | 244/300 (81%) |
| Partial | 24 (8%) | 48 (16%) |
| Unsupported | 2 (1%) | 8 (3%) |
| Answers fully supported | 184/205 (90%) | 158/205 (77%) |

Planted wrong-madde errors (with search): 210/210 caught, 202 marked
unsupported, so the judge is not just saying "supported" to everything.
(Closed book has no sources to plant from.)

**Bug found and fixed:** closed-book answers sometimes cite a fıkra
("TCK m. 99/6"); the judge looked up madde "99/6", found nothing and judged
without the text. Lookup now uses the madde number (chunks are whole
maddeler). One answer affected; re-judged ($0.003).

**Reading the unsupported claims.** With search (2): both apply the madde to
the facts of the question (e.g. "the fail stopped because the police came,
so it was not voluntary", TCK 36); the madde does not say that word for word,
so these are judge strictness more than errors. Closed book (9): several are
real mistakes: wrong madde (konfederasyon cited to TMK 96, which is about
federasyon), a claim that contradicts the text (HMK 341: manevi tazminat
davalarında istinaf sınırı), a time limit the cited madde does not contain
(TMK 769), and two citations of CMK 250, which is **repealed** (mülga).
**Conclusion:** on harder, less famous maddeler the gap is clearer than on the
public set: search raises fully supported answers from 77% to 90% and cuts
unsupported claims from 3% to 1%, while finding the right madde stays about
equal (91% vs 92%). Caveat: the judge is the same model family as the
answerer; a human check of the review files is still to do.
