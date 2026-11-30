"""Question in, checked answer out.

    1. search      find the maddeler (vector + citation lookup)
    2. answer      the LLM writes an answer from them, or says it can't
    3. check       code checks every citation (answer/citation_checker.py)
    4. retry once  if the check fails, the problems go back to the LLM
    5. refuse      if it still fails, the user gets a refusal, not a bad answer

At most 2 LLM calls per question. For law, a wrong citation is worse than
no answer, which is why step 5 refuses instead of showing the answer anyway.
"""

from dataclasses import dataclass, field

from answer.citation_checker import CheckResult, check
from answer.llm import Usage, get_provider
from answer.prompt import ANSWER_SCHEMA, INSTRUCTIONS, build_input
from search.hybrid import hybrid_search

TOP_K = 8          # maddeler given to the LLM
MAX_ATTEMPTS = 2   # first try + one retry with the checker's feedback

REFUSAL = ("Bu soruyu elimdeki kanunlara (Anayasa, TMK, TBK, TCK, CMK, HMK, İYUK) "
           "dayanarak güvenilir şekilde cevaplayamıyorum.")


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    reason: str                      # why refused / what part is not covered
    refusal_kind: str | None         # 'model' (sources don't cover it) or 'checker'
    citations: list[str]
    sources: list[str]               # what the LLM was given, in rank order
    attempts: int
    usage: Usage
    checks: list[CheckResult] = field(default_factory=list)


def ask(conn, question: str, provider=None) -> Answer:
    provider = provider or get_provider()
    hits = hybrid_search(conn, question, TOP_K)
    source_ids = [h.citation for h in hits]
    usage, checks, feedback = Usage(), [], None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        out, u = provider.generate_json(
            INSTRUCTIONS, build_input(question, hits, feedback), ANSWER_SCHEMA, "legal_answer"
        )
        usage += u

        if not out["answerable"]:
            return Answer(question, REFUSAL, True, out["reason"], "model", [],
                          source_ids, attempt, usage, checks)

        result = check(out["answer"], source_ids)
        checks.append(result)
        if result.ok:
            return Answer(question, out["answer"], False, out["reason"], None,
                          list(dict.fromkeys(result.cited)), source_ids, attempt, usage, checks)
        feedback = result.feedback()

    return Answer(question, REFUSAL, True, "Kaynak kontrolü başarısız:\n" + feedback,
                  "checker", [], source_ids, MAX_ATTEMPTS, usage, checks)
