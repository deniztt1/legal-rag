"""API tests without a database, model or LLM: those parts are replaced by fakes.

They check the HTTP layer only: input limits, response shapes, refusals as
normal answers, LLM failures as 502. The real pipeline has its own evals.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

from answer.llm import Usage  # noqa: E402
from answer.pipeline import Answer  # noqa: E402
from api import app as api  # noqa: E402
from search.retrieve import Hit  # noqa: E402


class FakeConn:
    def execute(self, *args):
        return None


def answer(refused=False):
    return Answer(
        question="Kiracı kaç aylık depozito verir?",
        text="En fazla üç aylık kira bedeli [TBK m. 342]." if not refused else "Cevaplayamıyorum.",
        refused=refused, reason="", refusal_kind="model" if refused else None,
        citations=[] if refused else ["TBK m. 342"], sources=["TBK m. 342", "TBK m. 299"],
        attempts=1, usage=Usage(100, 20, 0, 1.234))


class ApiTest(unittest.TestCase):
    def setUp(self):
        api.app.dependency_overrides[api.get_conn] = lambda: FakeConn()
        self.client = TestClient(api.app)  # no `with`: startup (DB pool, model) is skipped

    def tearDown(self):
        api.app.dependency_overrides.clear()

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_ask(self):
        with mock.patch.object(api.pipeline, "ask", return_value=answer()):
            r = self.client.post("/ask", json={"question": "Kiracı kaç aylık depozito verir?"})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertFalse(body["refused"])
        self.assertEqual(body["citations"], ["TBK m. 342"])
        self.assertEqual(body["usage"], {"llm_calls": 1, "input_tokens": 100,
                                         "output_tokens": 20, "seconds": 1.23})

    def test_refusal_is_200(self):
        with mock.patch.object(api.pipeline, "ask", return_value=answer(refused=True)):
            r = self.client.post("/ask", json={"question": "Bitcoin vergisi ne kadar?"})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["refused"])
        self.assertEqual(r.json()["refusal_kind"], "model")

    def test_llm_failure_is_502(self):
        with mock.patch.object(api.pipeline, "ask", side_effect=TimeoutError("slow")):
            r = self.client.post("/ask", json={"question": "Kiracı kaç aylık depozito verir?"})
        self.assertEqual(r.status_code, 502)
        self.assertIn("TimeoutError", r.json()["detail"])

    def test_question_limits(self):
        for q in ["", "ab", "x" * (api.MAX_QUESTION_CHARS + 1)]:
            r = self.client.post("/ask", json={"question": q})
            self.assertEqual(r.status_code, 422, q[:10])
        self.assertEqual(self.client.post("/ask", json={}).status_code, 422)

    def test_search(self):
        hits = [Hit(1, "TBK m. 342", "Güvence", "Kiracı...", 0.71)]
        with mock.patch.object(api.hybrid, "hybrid_search", return_value=hits) as fake:
            r = self.client.post("/search", json={"question": "depozito", "k": 3})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["results"][0]["citation"], "TBK m. 342")
        self.assertEqual(fake.call_args.args[2], 3)

    def test_search_k_limit(self):
        r = self.client.post("/search", json={"question": "depozito", "k": 50})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
