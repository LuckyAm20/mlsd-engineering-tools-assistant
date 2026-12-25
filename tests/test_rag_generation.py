"""Generation boundaries are tested without a running model or network access."""

import copy
import io
import json
import socket
import unittest
from unittest.mock import Mock, patch

from scripts.rag_generation import (
    MAX_REASON_CHARS,
    MAX_RESPONSE_BYTES,
    OllamaGenerator,
    validate_generation,
)


def context() -> dict:
    return {
        "query_text": "Чем измерить IOPS SSD?",
        "catalog_version": "test-catalog-sha256",
        "sources": [
            {
                "source_id": "fio:1",
                "tool_id": "fio",
                "name": "fio",
                "text": "fio generates storage IO workloads and measures IOPS.",
                "source_url": "https://github.com/axboe/fio",
                "line_start": 1,
                "line_end": 3,
            },
            {
                "source_id": "curl:1",
                "tool_id": "curl",
                "name": "curl",
                "text": "curl transfers data using URLs.",
                "source_url": "https://github.com/curl/curl",
            },
        ],
    }


def answer() -> dict:
    return {
        "status": "ok",
        "recommendations": [
            {"tool_id": "fio", "reason": "Измеряет IOPS диска.", "source_ids": ["fio:1"]}
        ],
    }


def envelope(payload: object = None) -> bytes:
    return json.dumps(
        {
            "done": True,
            "message": {
                "role": "assistant",
                "content": json.dumps(answer() if payload is None else payload, ensure_ascii=False),
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")


def response(body: bytes, status: int = 200, headers: dict | None = None) -> Mock:
    result = Mock()
    result.status = status
    head = {"Content-Type": "application/json", **(headers or {})}
    result.getheader.side_effect = lambda name, default=None: head.get(name, default)
    result.read.side_effect = io.BytesIO(body).read
    return result


class ValidationTests(unittest.TestCase):
    def test_valid_answer_is_copied_and_line_metadata_is_accepted(self):
        original, sources = answer(), context()
        validated = validate_generation(original, sources)
        self.assertEqual(validated, original)
        validated["recommendations"][0]["source_ids"].append("new")
        self.assertEqual(original["recommendations"][0]["source_ids"], ["fio:1"])

    def test_status_and_recommendation_count_must_agree(self):
        invalid = [
            {"status": "ok", "recommendations": []},
            {"status": "no_answer", "recommendations": answer()["recommendations"]},
            {"status": "unknown", "recommendations": []},
            {"status": [], "recommendations": []},
            {"status": "ok", "recommendations": "fio"},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_generation(value, context())
        self.assertEqual(
            validate_generation({"status": "no_answer", "recommendations": []}, context()),
            {"status": "no_answer", "recommendations": []},
        )

    def test_citations_must_support_the_same_tool_and_be_unique(self):
        invalid_items = [
            {"tool_id": "unknown"},
            {"tool_id": "curl"},
            {"source_ids": ["curl:1"]},
            {"source_ids": ["unknown:1"]},
            {"source_ids": []},
            {"source_ids": ["fio:1", "fio:1"]},
            {"source_ids": [None]},
            {"source_ids": "fio:1"},
        ]
        for change in invalid_items:
            value = answer()
            value["recommendations"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_generation(value, context())

    def test_duplicate_tools_and_more_than_three_tools_are_rejected(self):
        duplicate = answer()
        duplicate["recommendations"] *= 2
        with self.assertRaises(ValueError):
            validate_generation(duplicate, context())
        duplicate["recommendations"] *= 2
        with self.assertRaises(ValueError):
            validate_generation(duplicate, context())

    def test_missing_extra_fields_and_invalid_reasons_are_rejected(self):
        changes = [
            {"reason": " "},
            {"reason": None},
            {"reason": "x" * (MAX_REASON_CHARS + 1)},
            {"reason": "Документация https://evil.example/"},
            {"reason": "Документация [link](javascript:alert(1))"},
            {"source_url": "https://evil.example/"},
            {"actions": ["run shell"]},
        ]
        for change in changes:
            value = answer()
            value["recommendations"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_generation(value, context())
        value = answer()
        del value["recommendations"][0]["reason"]
        with self.assertRaises(ValueError):
            validate_generation(value, context())
        with self.assertRaises(ValueError):
            validate_generation({**answer(), "url": "https://evil.example/"}, context())

    def test_invalid_or_duplicate_context_sources_fail_closed(self):
        cases = []
        value = context()
        value["sources"].append(copy.deepcopy(value["sources"][0]))
        cases.append(value)
        for change in [{"text": ""}, {"source_url": "file:///etc/passwd"}, {"line_end": 0}]:
            value = context()
            value["sources"][0].update(change)
            cases.append(value)
        value = context()
        value["query_text"] = "x" * 1001
        cases.append(value)
        value = context()
        value["sources"][0]["text"] = "x" * 651
        cases.append(value)
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_generation(answer(), value)


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.connection = Mock()
        self.connection.sock = Mock()
        self.http_patch = patch(
            "scripts.rag_generation.http.client.HTTPConnection", return_value=self.connection
        )
        self.factory = self.http_patch.start()
        self.addCleanup(self.http_patch.stop)
        self.reply = response(envelope())
        self.connection.getresponse.return_value = self.reply

    def test_fixed_loopback_json_schema_and_nonstreaming_request(self):
        sources = context()
        sources["sources"][0]["unused_metadata"] = "ignored"
        with patch.dict("os.environ", {"HTTP_PROXY": "http://remote.invalid:8080"}):
            actual = OllamaGenerator("qwen2.5:7b", timeout=5).generate(sources)
        self.assertEqual(actual, answer())
        self.factory.assert_called_once_with("127.0.0.1", 11434, timeout=5.0)
        args, kwargs = self.connection.request.call_args
        self.assertEqual(args, ("POST", "/api/chat"))
        sent = json.loads(kwargs["body"])
        self.assertIs(sent["stream"], False)
        self.assertFalse(sent["format"]["additionalProperties"])
        self.assertEqual(sent["options"]["temperature"], 0)
        prompt = json.loads(sent["messages"][1]["content"])
        self.assertEqual(prompt["context"]["sources"][0]["line_start"], 1)
        self.assertNotIn("unused_metadata", prompt["context"]["sources"][0])
        self.assertNotIn("tools", sent)
        self.connection.connect.assert_called_once()
        self.reply.close.assert_called_once()
        self.connection.close.assert_called_once()

    def test_empty_sources_refuse_without_contacting_ollama(self):
        value = context()
        value["sources"] = []
        self.assertEqual(
            OllamaGenerator("test").generate(value), {"status": "no_answer", "recommendations": []}
        )
        self.factory.assert_not_called()

    def test_model_and_timeout_configuration_are_bounded(self):
        for name in ["", "https://remote/model", "model\nother", "qwen:cloud", "model:7b-cloud"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                OllamaGenerator(name)
        for timeout in [0, -1, 121, float("nan"), float("inf"), True, "45"]:
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                OllamaGenerator("test", timeout=timeout)

    def test_http_redirects_and_errors_are_not_followed(self):
        for status in [301, 307, 404, 500]:
            self.connection.getresponse.return_value = response(b"", status=status)
            with self.subTest(status=status), self.assertRaises(ValueError):
                OllamaGenerator("test").generate(context())
        self.assertEqual(self.connection.request.call_count, 4)

    def test_invalid_utf8_json_envelopes_and_model_output_are_rejected(self):
        cases = [
            b"\xff",
            b"not json",
            b'{"done":true,"done":false}',
            b'{"done":NaN}',
            json.dumps({"done": False, "message": {"content": "{}"}}).encode(),
            json.dumps(
                {"done": True, "message": {"role": "assistant", "content": '{"status":NaN}'}}
            ).encode(),
            json.dumps(
                {
                    "done": True,
                    "message": {
                        "role": "assistant",
                        "content": '{"status":"ok","status":"no_answer","recommendations":[]}',
                    },
                }
            ).encode(),
            envelope({"status": "ok", "recommendations": []}),
        ]
        for body in cases:
            self.connection.getresponse.return_value = response(body)
            with self.subTest(body=body), self.assertRaises(ValueError):
                OllamaGenerator("test").generate(context())

    def test_response_body_and_declared_length_have_limits(self):
        for body, headers in [
            (b"x" * (MAX_RESPONSE_BYTES + 1), {}),
            (b"", {"Content-Length": str(MAX_RESPONSE_BYTES + 1)}),
            (b"", {"Content-Length": "-1"}),
            (envelope(), {"Content-Length": str(len(envelope()) + 1)}),
            (b"{}", {"Content-Type": "text/plain"}),
        ]:
            self.connection.getresponse.return_value = response(body, headers=headers)
            with self.subTest(headers=headers), self.assertRaises(ValueError):
                OllamaGenerator("test").generate(context())

    def test_socket_errors_are_normalized_and_connection_is_closed(self):
        self.connection.request.side_effect = OSError("connection refused")
        with self.assertRaises(ValueError):
            OllamaGenerator("test").generate(context())
        self.connection.close.assert_called_once()

    def test_watchdog_shuts_down_socket_even_when_response_owns_it(self):
        owned_socket = self.connection.sock
        with patch("scripts.rag_generation.threading.Timer") as timer_factory:
            timer = timer_factory.return_value

            def timed_response():
                self.connection.sock = None
                timer_factory.call_args.args[1]()
                return self.reply

            self.connection.getresponse.side_effect = timed_response
            with self.assertRaisesRegex(ValueError, "timed out"):
                OllamaGenerator("test").generate(context())
            owned_socket.shutdown.assert_called_once_with(socket.SHUT_RDWR)
            timer.cancel.assert_called_once()
            timer.join.assert_called_once()
            self.reply.close.assert_called_once()

    def test_watchdog_interrupts_a_blocked_read_without_a_live_server(self):
        local_socket, peer = socket.socketpair()
        self.addCleanup(local_socket.close)
        self.addCleanup(peer.close)
        self.connection.sock = local_socket
        self.reply.read.side_effect = local_socket.recv
        with self.assertRaisesRegex(ValueError, "timed out"):
            OllamaGenerator("test", timeout=0.1).generate(context())
        self.assertTrue(self.reply.read.called)


if __name__ == "__main__":
    unittest.main()
