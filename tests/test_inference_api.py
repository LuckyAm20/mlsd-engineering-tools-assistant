import os
import unittest
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

from fastapi.testclient import TestClient

from scripts.load_test_hw4 import Sample, summarize, validate_reply
from scripts.rag_demo import RagDemo
from service.app import app

SUPPORTED = "Чем измерить TCP и UDP пропускную способность сети?"
UNSUPPORTED = "Чем распознать текст на отсканированном архивном документе?"
PROCESS_TRACE = "Как записать системные вызовы и ошибки запущенного процесса Linux по PID?"


class InferenceAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        contexts = ExitStack()
        cls.addClassCleanup(contexts.close)
        contexts.enter_context(
            patch.dict(os.environ, {"APP_CATALOG_SIZE": "100", "APP_MAX_INFLIGHT": "8"})
        )
        cls.client = contexts.enter_context(TestClient(app))

    def test_readiness_and_manual_catalog_share_the_loaded_snapshot(self):
        self.assertEqual(self.client.get("/healthz").json(), {"status": "ok"})
        ready = self.client.get("/readyz").json()
        catalog = self.client.get("/api/v1/catalog").json()
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["catalog_size"], 100)
        self.assertEqual(ready["catalog_version"], catalog["catalog_version"])
        ids = [row["tool_id"] for row in catalog["tools"]]
        self.assertEqual(len(ids), 100)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue(all(row["source_url"].startswith("https://") for row in catalog["tools"]))

    def test_search_adds_catalog_descriptions_and_keeps_citations(self):
        response = self.client.post(
            "/api/v1/search", json={"query": f" {SUPPORTED} "}, headers={"X-Request-ID": "test.42"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Request-ID"], "test.42")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        body = response.json()
        engine = app.state.runtime.engine
        expected = engine.answer(SUPPORTED)
        for item in expected["recommendations"]:
            item["description_ru"] = engine.tools.at[item["tool_id"], "description_ru"]
        self.assertEqual(body, expected)
        self.assertEqual(body["recommendations"][0]["tool_id"], "iperf3")
        self.assertLessEqual(len(body["recommendations"]), 3)
        for item in body["recommendations"]:
            sources = [src for src in body["sources"] if src["source_id"] in item["source_ids"]]
            self.assertTrue(sources)
            self.assertTrue(all(src["tool_id"] == item["tool_id"] for src in sources))

    def test_process_trace_uses_functional_excerpts_without_changing_candidate_order(self):
        response = self.client.post("/api/v1/search", json={"query": PROCESS_TRACE})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        cli = RagDemo().answer(PROCESS_TRACE)
        tool_ids = [item["tool_id"] for item in body["recommendations"]]
        self.assertEqual(tool_ids, [item["tool_id"] for item in cli["recommendations"]])
        self.assertEqual(tool_ids[0], "strace")
        excerpts = {source["tool_id"]: source["text"] for source in body["sources"]}
        self.assertIn("system calls", excerpts["strace"])
        self.assertIn("system calls", excerpts["sysdig"])
        self.assertIn("dynamic library calls", excerpts["ltrace"])

    def test_refusal_is_a_successful_empty_response(self):
        response = self.client.post("/api/v1/search", json={"query": UNSUPPORTED})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "no_answer")
        self.assertFalse(body["generation_used"])
        self.assertEqual(body["recommendations"], [])
        self.assertEqual(body["sources"], [])

    def test_request_validation_and_size_limit(self):
        invalid_bodies = (
            {"query": ""},
            {"query": "   "},
            {"query": "x" * 1001},
            {"query": 20},
            {"query": SUPPORTED, "model": "custom"},
            {},
        )
        for body in invalid_bodies:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/api/v1/search", json=body).status_code, 422)
        self.assertEqual(
            self.client.post("/api/v1/search", json={"query": "x" * 9000}).status_code, 413
        )
        self.assertEqual(self.client.post("/api/v1/search", content=b"not JSON").status_code, 415)
        invalid_json = self.client.post(
            "/api/v1/search", content=b"{", headers={"Content-Type": "application/json"}
        )
        self.assertEqual(invalid_json.status_code, 422)

    def test_overload_returns_retry_hint(self):
        with patch.object(app.state.runtime.slots, "locked", return_value=True):
            reply = self.client.post("/api/v1/search", json={"query": SUPPORTED})
        self.assertEqual(reply.status_code, 503)
        self.assertEqual(reply.headers["Retry-After"], "1")
        self.assertEqual(reply.json()["detail"]["code"], "overloaded")

    def test_load_client_checks_citations_against_catalog(self):
        response = self.client.post("/api/v1/search", json={"query": SUPPORTED}).json()
        catalog = self.client.get("/api/v1/catalog").json()
        tools = {
            card["tool_id"]: (card["name"], card["source_url"], card["description_ru"])
            for card in catalog["tools"]
        }
        version = catalog["catalog_version"]
        self.assertEqual(validate_reply(response, SUPPORTED, version, tools), "ok")

        duplicates = deepcopy(response)
        duplicates["recommendations"].append(duplicates["recommendations"][0])
        with self.assertRaises(ValueError):
            validate_reply(duplicates, SUPPORTED, version, tools)

        broken_lines = deepcopy(response)
        broken_lines["sources"][0]["line_end"] = 0
        with self.assertRaises(ValueError):
            validate_reply(broken_lines, SUPPORTED, version, tools)

        wrong_purpose = deepcopy(response)
        wrong_purpose["recommendations"][0]["description_ru"] = "Неверное назначение."
        with self.assertRaises(ValueError):
            validate_reply(wrong_purpose, SUPPORTED, version, tools)

        with self.assertRaises(KeyError):
            validate_reply(response, SUPPORTED, version, {})

    def test_load_summary_does_not_count_transport_error_as_response(self):
        sample = Sample("ocr", "no_answer", 0, "transport_error", 2)
        row = summarize(1, 1, 1.0, [sample])
        self.assertEqual(row["completed"], 1)
        self.assertEqual(row["responses_per_second"], 0)


if __name__ == "__main__":
    unittest.main()
