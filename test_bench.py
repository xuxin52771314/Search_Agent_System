import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import httpx2

from bench import run
from datasets_aa import SIZES, browsecomp_item
from evaluate import Counts, f1, judge
from report import summary, write
from search_tools import public_ip, screen


async def fake_http(request):
    body = json.loads(request.content)
    if request.url.host == "search.example":
        assert body == {"query": "capital", "count": 10}
        return httpx.Response(
            200,
            request=request,
            json={"results": [{"url": "https://example.org", "title": "Paris"}]},
        )
    assert request.url.path.endswith("/responses")
    assert body["reasoning"]["effort"] == "medium"
    text = "Paris"
    if "text" in body and "format" in body["text"]:
        assert request.url.host == "judge.example"
        assert request.headers["authorization"] == "Bearer mock-judge"
        assert body["model"] == "test-judge"
        counts = {"predicted": 1, "reference": 1, "matched": 1, "explicit_empty": False}
        grade = (
            counts if body["text"]["format"]["name"] == "Counts" else {"correct": True}
        )
        text = json.dumps(dict(**grade, explanation="Match"))
    else:
        assert str(request.url) == "https://model.example/v1/responses"
        assert request.headers["authorization"] == "Bearer mock-main"
        assert body["model"] == "gpt-5.6-luna"
        assert body["max_output_tokens"] == 2000
        assert body["reasoning"]["summary"] == "auto"
    output = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "annotations": [], "text": text}],
    }
    if body.get("tools"):
        assert {t["name"] for t in body["tools"]} == {
            "web_search",
            "web_fetch",
            "finish",
        }
        n = sum(t.get("type") == "function_call_output" for t in body["input"])
        name, args = [
            ("web_search", {"query": "capital"}),
            ("web_fetch", {"url": "https://example.org"}),
            ("finish", {"answer": "Paris"}),
        ][n]
        output = {
            "type": "function_call",
            "name": name,
            "arguments": json.dumps(args),
            "call_id": f"call_{n}",
            "id": f"fc_{n}",
        }
    return httpx2.Response(
        200,
        request=request,
        json={
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "model": body["model"],
            "status": "completed",
            "output": [output],
            "parallel_tool_calls": True,
            "tools": [],
            "tool_choice": "auto",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        },
    )


class Tests(unittest.IsolatedAsyncioTestCase):
    def test_browsecomp_formats(self):
        plain = {
            "id": "example",
            "problem": "Question",
            "answer": "Answer",
            "metadata": {"problem_topic": "Test"},
        }
        encoded = {
            "id": "example",
            "problem": "encoded-question",
            "answer": "encoded-answer",
            "problem_topic": "Test",
            "canary": "marker",
        }
        with patch(
            "datasets_aa.read_field", side_effect=["Question", "Answer"]
        ) as decode:
            self.assertEqual(browsecomp_item(plain), plain)
            decode.assert_not_called()
            self.assertEqual(browsecomp_item(encoded), plain)
            self.assertEqual(decode.call_count, 2)

    def test_search_api(self):
        cfg = tomllib.loads(Path(__file__).with_name("providers.toml").read_text())[
            "search_api"
        ]
        body = {
            "results": {
                "result": [
                    {"url": "https://example.org", "snippet": "text"},
                    {"url": "https://example.net", "title": "CANARY"},
                ]
            }
        }
        self.assertEqual(
            screen(body, cfg["paths"], "CANARY"), (["https://example.org"], 1)
        )
        self.assertEqual(body["results"]["result"][0]["snippet"], "text")

    def test_equal_weight_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "baseline").mkdir()
            manifest = {
                "model": "test",
                "providers": {"baseline": None},
                "prices": {
                    "input": None,
                    "cached": None,
                    "output": None,
                    "output_tps": None,
                },
                "tasks": {
                    "deepsearchqa": ["a", "b"],
                    "browsecomp": ["c"],
                    "omniscience": ["d"],
                },
            }
            write(root / "manifest.json", manifest)
            self.assertIsNone(summary(root)["baseline"]["index"])
            for suite, ids in manifest["tasks"].items():
                for i in ids:
                    write(
                        root / "baseline" / (i + ".json"),
                        {
                            "suite": suite,
                            "score": int(i in "ab"),
                            "input_tokens": 1,
                            "answer_tokens": 1,
                            "reasoning_tokens": 0,
                            "cached_estimate": 0,
                            "trace": [],
                            "seconds": 1,
                            "submitted": True,
                        },
                    )
            self.assertAlmostEqual(summary(root)["baseline"]["index"], 100 / 3)

    def test_f1(self):
        def score(p, r, m, e=False):
            return f1(
                Counts(
                    predicted=p,
                    reference=r,
                    matched=m,
                    explicit_empty=e,
                    explanation="",
                )
            )

        self.assertEqual(score(2, 3, 2), 0.8)
        self.assertEqual(score(0, 0, 0, True), 1)
        self.assertEqual(score(0, 0, 0), 0)
        with self.assertRaises(ValueError):
            score(1, 0, 1)

    async def test_timeout(self):
        self.assertEqual((await judge(None, None, {}, ""))["score"], 0)

    def test_filter(self):
        self.assertFalse(public_ip("127.0.0.1"))
        self.assertFalse(public_ip("::1"))
        body = {
            "data": {
                "items": [{"url": "https://example.org/DeepSearchQA"}]
                + [{"url": "https://example.org/" + str(i)} for i in range(12)]
            }
        }
        urls, n = screen(body, ["data.items"], "")
        self.assertEqual((len(urls), n), (9, 4))
        self.assertEqual(len(body["data"]["items"]), 9)

    async def test_pipeline(self):
        cfg = {
            "url": "https://search.example/v1",
            "key": "TEST_KEY",
            "header": "Authorization",
            "query": "query",
            "count": "count",
            "paths": ["results"],
            "usd_per_1k": 1,
        }
        tasks = [
            {
                "id": s,
                "suite": s,
                "question": "Capital of France?",
                "reference": "Paris",
                "kind": "Single Answer",
                "domain": "",
                "canary": "",
            }
            for s in SIZES
        ]
        manifest = {
            "providers": {"baseline": None, "test": cfg},
            "model": "gpt-5.6-luna",
            "endpoint": "https://model.example/v1",
            "max_output_tokens": 2000,
            "judge_model": "test-judge",
            "judge_endpoint": "https://judge.example/v1",
            "context": 400000,
            "tasks": {s: [s] for s in SIZES},
            "prices": {"input": 1, "cached": 0.1, "output": 2, "output_tps": 10},
        }
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "mock-judge",
                    "HUAYAN_API_KEY": "mock-main",
                    "TEST_KEY": "mock",
                    "OPENAI_BASE_URL": "https://judge.example/v1",
                },
            ),
            patch.object(
                httpx.AsyncClient, "_send_single_request", side_effect=fake_http
            ) as calls,
            patch.object(
                httpx2.AsyncClient, "_send_single_request", side_effect=fake_http
            ) as models,
            patch(
                "search_tools.page_text", return_value=("https://example.org", "Paris")
            ),
        ):
            root = Path(d)
            await run(root, manifest, tasks, 2)
            report = json.loads((root / "summary.json").read_text())
            self.assertEqual(report["test"]["index"], 100)
            self.assertEqual(report["test"]["searches"], 1)
            self.assertEqual(report["test"]["input_tokens"], 300)
            self.assertEqual(report["baseline"]["searches"], 0)
            self.assertEqual(report["test"]["lift"], 0)
            calls.reset_mock()
            models.reset_mock()
            await run(root, manifest, tasks, 1)
            self.assertEqual(calls.call_count, 0)
            self.assertEqual(models.call_count, 0)
