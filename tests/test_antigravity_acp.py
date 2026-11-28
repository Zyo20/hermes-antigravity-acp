"""Unit and mocked ACP protocol tests for the antigravity-acp Hermes plugin."""

from __future__ import annotations

import importlib.util
import io
import json
import queue
import sys
import unittest
from pathlib import Path
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _load_plugin_package():
    """Load the plugin directory as package ``antigravity_acp`` using Hermes's layout."""
    try:
        import hermes_bootstrap  # noqa: F401
    except ImportError:
        pass
    if "antigravity_acp" in sys.modules:
        return sys.modules["antigravity_acp"]
    init_path = PLUGIN_ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "antigravity_acp",
        init_path,
        submodule_search_locations=[str(PLUGIN_ROOT)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {init_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["antigravity_acp"] = module
    spec.loader.exec_module(module)
    return module


class _FakePipeStdin(io.TextIOBase):
    """Thread-safe writable stdin pipe feeding JSON-RPC requests into a fake ACP server."""

    def __init__(self, on_line):
        super().__init__()
        self._buf = ""
        self._on_line = on_line
        self._closed = False
        self.written_lines: list[str] = []

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if self._closed:
            raise BrokenPipeError("stdin closed")
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.written_lines.append(line)
            self._on_line(line)
        return len(s)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        self._closed = True
        super().close()


class _FakeQueueStream:
    """Line-by-line blocking iterator backed by a Queue (``None`` signals EOF)."""

    def __init__(self) -> None:
        self._q: queue.Queue[str | None] = queue.Queue()
        self._eof = False

    def push(self, line: str) -> None:
        self._q.put(line)

    def close(self) -> None:
        if not self._eof:
            self._eof = True
            self._q.put(None)

    def __iter__(self):
        return self

    def __next__(self) -> str:
        item = self._q.get()
        if item is None:
            raise StopIteration
        return item


class _FakeACPProcess:
    """In-memory subprocess.Popen stand-in speaking ACP JSON-RPC over stdio."""

    def __init__(self, handler, *, stderr_lines: list[str] | None = None, exit_code: int | None = None):
        self._handler = handler
        self.stdout = _FakeQueueStream()
        self.stderr = _FakeQueueStream()
        self.stdin = _FakePipeStdin(self._handle_stdin_line)
        self.requests: list[dict] = []
        self.client_responses: list[dict] = []
        self.returncode: int | None = exit_code
        self.terminated = False
        self.killed = False
        for line in stderr_lines or []:
            self.stderr.push(line + "\n")
        if exit_code is not None:
            self.stdout.close()
            self.stderr.close()

    def _emit(self, payload: dict) -> None:
        self.stdout.push(json.dumps(payload) + "\n")

    def _handle_stdin_line(self, line: str) -> None:
        if not line.strip():
            return
        msg = json.loads(line)
        if "method" in msg:
            self.requests.append(msg)
            self._handler(msg, self._emit, self)
        else:
            self.client_responses.append(msg)

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = 0
        self.stdout.close()
        self.stderr.close()

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = -9
        self.stdout.close()
        self.stderr.close()

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def _sample_session_payload() -> dict:
    """Realistic ``session/new`` response matching ``agy acp --stdio`` shape."""
    return {
        "sessionId": "sess-123",
        "configOptions": [
            {
                "id": "model",
                "category": "model",
                "currentValue": "gemini-4-neon",
                "options": [
                    {"value": "gemini-4-neon", "name": "Gemini 4 Neon"},
                    {"value": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"},
                    {"value": "claude-opus-5-5", "name": "Claude Opus 5.5"},
                    {"value": "gpt-oss-120b-medium", "name": "GPT-OSS 120B Medium"},
                ],
            },
            {
                "id": "thought_level",
                "category": "thought_level",
                "currentValue": "medium",
                "options": [
                    {"value": "low", "name": "Low"},
                    {"value": "medium", "name": "Medium"},
                    {"value": "high", "name": "High"},
                    {"value": "xhigh", "name": "Extra High"},
                ],
            },
        ],
        "models": {
            "currentModelId": "gemini-4-neon-medium",
            "availableModels": [
                {"modelId": "gemini-4-neon-low", "name": "Gemini 4 Neon (low)"},
                {"modelId": "gemini-4-neon-medium", "name": "Gemini 4 Neon (medium)"},
                {"modelId": "gemini-4-neon-high", "name": "Gemini 4 Neon (high)"},
                {"modelId": "gemini-4-neon-xhigh", "name": "Gemini 4 Neon (xhigh)"},
                {"modelId": "gemini-3.8-flash-low", "name": "Gemini 3.8 Flash (low)"},
                {"modelId": "gemini-3.8-flash-high", "name": "Gemini 3.8 Flash (high)"},
                {"modelId": "claude-opus-5-5-low", "name": "Claude Opus 5.5 (low)"},
                {"modelId": "claude-opus-5-5-medium", "name": "Claude Opus 5.5 (medium)"},
                {"modelId": "claude-opus-5-5-high", "name": "Claude Opus 5.5 (high)"},
                {"modelId": "gpt-oss-120b-medium", "name": "GPT-OSS 120B Medium"},
            ],
        },
        "_meta": {
            "antigravity": {
                "tier": {"id": "g1-pro-tier", "name": "Google AI Pro"},
            }
        },
    }


class CatalogTests(unittest.TestCase):
    """Tests for catalog parsing and effort splitting in ``catalog.py``."""

    @classmethod
    def setUpClass(cls):
        _load_plugin_package()
        from antigravity_acp import catalog

        cls.catalog = catalog

    def test_parse_session_catalog_models_efforts_and_tier(self):
        session = _sample_session_payload()
        parsed = self.catalog.parse_session_catalog(session)

        self.assertEqual(
            parsed["model_ids"],
            ["gemini-4-neon", "gemini-3.8-flash", "claude-opus-5-5", "gpt-oss-120b-medium"],
        )
        self.assertIn("gemini-4-neon-xhigh", parsed["available_model_ids"])
        self.assertEqual(parsed["tier"], {"id": "g1-pro-tier", "name": "Google AI Pro"})

        thought_levels = parsed["thought_levels_by_model"]
        self.assertEqual(thought_levels["gemini-4-neon"], ("low", "medium", "high", "xhigh"))
        self.assertEqual(thought_levels["gemini-3.8-flash"], ("low", "high"))
        self.assertEqual(thought_levels["claude-opus-5-5"], ("low", "medium", "high"))
        self.assertEqual(thought_levels["gpt-oss-120b-medium"], ())

        by_id = {row["id"]: row for row in parsed["models"]}
        self.assertEqual(by_id["gemini-4-neon"]["label"], "Gemini 4 Neon")
        self.assertEqual(by_id["gemini-4-neon"]["note"], "efforts: low/medium/high/xhigh")
        self.assertEqual(by_id["gpt-oss-120b-medium"]["note"], "")

    def test_parse_session_catalog_fallback_without_config_options(self):
        session = {
            "sessionId": "sess-legacy",
            "models": {
                "currentModelId": "gemini-4-neon-high",
                "availableModels": [
                    {"modelId": "gemini-4-neon-low", "name": "Gemini 4 Neon"},
                    {"modelId": "gemini-4-neon-high", "name": "Gemini 4 Neon"},
                    {"modelId": "gpt-oss-120b-medium", "name": "GPT-OSS 120B Medium"},
                ],
            },
        }
        parsed = self.catalog.parse_session_catalog(session)
        self.assertEqual(parsed["model_ids"], ["gemini-4-neon", "gpt-oss-120b-medium"])
        self.assertIsNone(parsed["tier"])

    def test_split_model_and_effort(self):
        base_models = ("gemini-4-neon", "claude-opus-5-5", "gpt-oss-120b-medium")

        self.assertEqual(self.catalog.split_model_and_effort("gemini-4-neon", base_models), ("gemini-4-neon", None))
        self.assertEqual(self.catalog.split_model_and_effort("gemini-4-neon-xhigh", base_models), ("gemini-4-neon", "xhigh"))
        self.assertEqual(self.catalog.split_model_and_effort("claude-opus-5-5-low", base_models), ("claude-opus-5-5", "low"))
        # Fixed ID ending in -medium stays intact when it's in base_models!
        self.assertEqual(
            self.catalog.split_model_and_effort("gpt-oss-120b-medium", base_models),
            ("gpt-oss-120b-medium", None),
        )
        # Unknown model passes through unchanged
        self.assertEqual(self.catalog.split_model_and_effort("custom-model-high", base_models), ("custom-model-high", None))

    def test_strip_provider_prefix_and_prefixed_effort_splitting(self):
        self.assertEqual(self.catalog.strip_provider_prefix("antigravity-acp/gemini-4-hydrogen"), "gemini-4-hydrogen")
        self.assertEqual(self.catalog.strip_provider_prefix("agy:gemini-4-neon-xhigh"), "gemini-4-neon-xhigh")
        self.assertEqual(self.catalog.strip_provider_prefix("ANTIGRAVITY/claude-opus-5-5"), "claude-opus-5-5")
        self.assertEqual(self.catalog.strip_provider_prefix("gemini-4-neon"), "gemini-4-neon")

        base_models = ("gemini-4-neon", "gemini-4-hydrogen")
        self.assertEqual(
            self.catalog.split_model_and_effort("antigravity-acp/gemini-4-hydrogen", base_models),
            ("gemini-4-hydrogen", None),
        )
        self.assertEqual(
            self.catalog.split_model_and_effort("agy:gemini-4-neon-xhigh", base_models),
            ("gemini-4-neon", "xhigh"),
        )


def _google_quota_rpc_error(reason: str, *, retry_delay: str | None = None, reset_delay: str | None = None) -> dict:
    """JSON-RPC error shaped like ``agy acp`` forwarding a Google ``google.rpc.Status`` 429."""
    details: list[dict] = [
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": reason,
            "domain": "cloudcode-pa.googleapis.com",
            "metadata": {"model": "gemini-4-hydrogen", **({"quotaResetDelay": reset_delay} if reset_delay else {})},
        }
    ]
    if retry_delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    status = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Resource has been exhausted", "details": details}}
    return {"code": -32603, "message": "Internal error: 429 RESOURCE_EXHAUSTED", "data": json.dumps(status)}


class QuotaParsingTests(unittest.TestCase):
    """Unit tests for ``quota.py`` Google 429 detail parsing."""

    @classmethod
    def setUpClass(cls):
        _load_plugin_package()
        from antigravity_acp import quota

        cls.quota = quota

    def test_parse_duration_seconds(self):
        parse = self.quota.parse_duration_seconds
        self.assertEqual(parse("41s"), 41.0)
        self.assertEqual(parse("1.5s"), 1.5)
        self.assertEqual(parse("2h3m4s"), 7384.0)
        self.assertEqual(parse("500ms"), 0.5)
        self.assertEqual(parse({"seconds": "3", "nanos": 500000000}), 3.5)
        self.assertIsNone(parse("soon"))
        self.assertIsNone(parse(True))

    def test_parse_nested_json_string_details(self):
        details = self.quota.parse_quota_details(_google_quota_rpc_error("RATE_LIMIT_EXCEEDED", retry_delay="7s"), now=1000.0)
        self.assertEqual(details["http_status"], 429)
        self.assertEqual(details["status"], "RESOURCE_EXHAUSTED")
        self.assertIn("RATE_LIMIT_EXCEEDED", details["reasons"])
        self.assertEqual(details["retry_after"], 7.0)
        self.assertEqual(details["reset_at"], 1007.0)
        self.assertEqual(self.quota.classify_quota(details), "rate")

    def test_reset_timestamp_and_text_delay(self):
        details = self.quota.parse_quota_details(
            {"message": "x", "data": {"error": {"code": 429, "details": [{"metadata": {"quotaResetTimeStamp": "2030-01-01T00:00:00Z"}}]}}},
            now=1000.0,
        )
        self.assertGreater(details["reset_at"], 1.8e9)
        self.assertEqual(self.quota.classify_quota(details), "hard")

        text_only = self.quota.parse_quota_details("You have exhausted your capacity on this model. Your quota will reset after 1h5m.", now=0.0)
        self.assertEqual(text_only["retry_after"], 3900.0)
        self.assertEqual(self.quota.classify_quota(text_only), "hard")
        self.assertIn("retry in 1h5m", self.quota.summarize_quota(text_only, now=0.0))

    def test_non_quota_errors_yield_nothing(self):
        self.assertEqual(self.quota.parse_quota_details({"code": -32602, "message": "Invalid params"}), {})
        self.assertIsNone(self.quota.classify_quota({}))


class WarmMatchingTests(unittest.TestCase):
    """Pure history-matching rules in ``warm.py``."""

    @classmethod
    def setUpClass(cls):
        _load_plugin_package()
        from antigravity_acp import warm

        cls.warm = warm

    def _session(self, sent, reply_text):
        ws = self.warm.WarmSession(
            conn=mock.Mock(),
            config_key="k",
            seen_keys=[self.warm.message_key(m) for m in sent],
            reply=self.warm.reply_signature(reply_text),
        )
        return ws

    def test_message_key_ignores_ids_and_extra_fields(self):
        key = self.warm.message_key
        a = {"role": "assistant", "content": "x", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"b": 1, "a": 2}'}}]}
        b = {"role": "assistant", "content": "x ", "reasoning": "r", "tool_calls": [
            {"id": "call_zz", "type": "function", "function": {"name": "f", "arguments": {"a": 2, "b": 1}}}]}
        self.assertEqual(key(a), key(b))
        self.assertNotEqual(key({"role": "user", "content": "x"}), key({"role": "user", "content": "y"}))

    def test_reply_signature_and_assistant_matching(self):
        raw = 'Let me check.\n<tool_call>{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}</tool_call>'
        sig = self.warm.reply_signature(raw)
        self.assertEqual(sig, (("ls",), "Let me check."))
        stored = {"role": "assistant", "content": "Let me check.", "tool_calls": [{"function": {"name": "ls", "arguments": "{}"}}]}
        self.assertTrue(self.warm.assistant_matches(stored, sig))
        self.assertTrue(self.warm.assistant_matches({**stored, "content": None}, sig))
        self.assertFalse(self.warm.assistant_matches({**stored, "tool_calls": []}, sig))
        self.assertFalse(self.warm.assistant_matches({"role": "assistant", "content": "Something else"}, (( ), "Hello")))

    def test_match_delta_start_cases(self):
        sent = [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]
        ws = self._session(sent, "Hello!")
        reply = {"role": "assistant", "content": "Hello!"}
        new_user = {"role": "user", "content": "next"}
        self.assertEqual(self.warm.match_delta_start(ws, [*sent, reply, new_user]), (3, "hit"))
        self.assertEqual(self.warm.match_delta_start(ws, sent)[1], "no-new-messages")  # retry of the same request
        edited = [{"role": "system", "content": "S2"}, sent[1], reply, new_user]
        ws.seen_payloads = [self.warm.message_payload(m) for m in sent]
        reason = self.warm.match_delta_start(ws, edited)[1]
        self.assertTrue(reason.startswith("history-changed@0/2["), reason)
        self.assertIn("fields=content", reason)
        self.assertIn("len=1->2", reason)
        self.assertIn("at=1", reason)
        other_reply = {"role": "assistant", "content": "A different model said this"}
        self.assertEqual(self.warm.match_delta_start(ws, [*sent, other_reply, new_user])[1], "reply-differs")
        self.assertEqual(
            self.warm.match_delta_start(ws, [*sent, reply, new_user, {"role": "assistant", "content": "x"}, new_user])[1],
            "foreign-assistant",
        )


class _MultiTurnACP:
    """Fake ``agy acp`` serving many ``session/prompt`` turns on one process; replies come from a list."""

    def __init__(self, replies, *, usage=None):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.methods: list[str] = []
        self.usage = usage or {"inputTokens": 100, "outputTokens": 5, "cachedReadTokens": 90}
        self.proc = _FakeACPProcess(self._handle)

    def _handle(self, msg, emit, proc):
        method = msg["method"]
        self.methods.append(method)
        req_id = msg["id"]
        if method == "initialize":
            emit({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
        elif method == "session/new":
            emit({"jsonrpc": "2.0", "id": req_id, "result": _sample_session_payload()})
        elif method == "session/prompt":
            self.prompts.append(msg["params"]["prompt"][0]["text"])
            text = self.replies.pop(0)
            emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "sess-123", "update": {
                "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}}})
            emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": self.usage}})
        else:
            emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": _sample_session_payload()["configOptions"]}})


class WarmSessionProtocolTests(unittest.TestCase):
    """Warm reuse across calls and client instances, with a fake multi-turn ACP server."""

    @classmethod
    def setUpClass(cls):
        _load_plugin_package()
        from antigravity_acp import warm
        from antigravity_acp.client import AntigravityACPClient

        cls.AntigravityACPClient = AntigravityACPClient
        cls.warm = warm

    def setUp(self):
        self.AntigravityACPClient.clear_caches()

    def tearDown(self):
        self.AntigravityACPClient.clear_caches()

    def _client(self, proc):
        client = self.AntigravityACPClient(command="agy", args=["acp", "--stdio"], acp_cwd="/tmp")
        spawn = mock.patch.object(client, "_spawn", return_value=proc) if proc is not None else mock.patch.object(
            client, "_spawn", side_effect=AssertionError("unexpected spawn"))
        spawn.start()
        self.addCleanup(spawn.stop)
        return client

    def test_second_turn_reuses_process_and_sends_only_new_messages(self):
        fake = _MultiTurnACP(["Hello!", "Second answer"])
        history = [
            {"role": "system", "content": "SYSTEM_CANARY rules"},
            {"role": "user", "content": "hi"},
        ]
        first = self._client(fake.proc).chat.completions.create(model="gemini-4-neon", messages=history)
        self.assertEqual(first.choices[0].message.content, "Hello!")
        self.assertFalse(fake.proc.terminated)
        self.assertEqual(self.warm.POOL.idle_count(), 1)

        history += [{"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "NEW_QUESTION"}]
        second_client = self._client(None)  # a new per-request client; must not spawn
        with self.assertLogs("antigravity_acp.client", level="INFO") as logs:
            second = second_client.chat.completions.create(model="gemini-4-neon", messages=history)
        self.assertEqual(second.choices[0].message.content, "Second answer")
        self.assertEqual(fake.methods.count("initialize"), 1)
        self.assertEqual(fake.methods.count("session/new"), 1)
        self.assertEqual(fake.methods.count("session/prompt"), 2)
        self.assertIn("SYSTEM_CANARY", fake.prompts[0])
        delta = fake.prompts[1]
        self.assertTrue(delta.startswith("New messages since your last reply:"))
        self.assertIn("NEW_QUESTION", delta)
        self.assertNotIn("SYSTEM_CANARY", delta)
        self.assertNotIn("Hello!", delta)
        self.assertEqual(second.usage.prompt_tokens_details.cached_tokens, 90)
        self.assertTrue(any("warm=hit(turn=2)" in line for line in logs.output))

    def test_tool_loop_sends_tool_results_as_delta(self):
        call = '<tool_call>{"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}</tool_call>'
        fake = _MultiTurnACP([call, "Done listing"])
        history = [{"role": "user", "content": "list files"}]
        first = self._client(fake.proc).chat.completions.create(model="gemini-4-neon", messages=history)
        tool_calls = first.choices[0].message.tool_calls
        self.assertEqual(tool_calls[0].function.name, "ls")
        history += [
            {"role": "assistant", "content": first.choices[0].message.content or "", "tool_calls": [
                {"id": tool_calls[0].id, "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": tool_calls[0].id, "name": "ls", "content": "TOOL_OUTPUT_CANARY"},
        ]
        second = self._client(None).chat.completions.create(model="gemini-4-neon", messages=history)
        self.assertEqual(second.choices[0].message.content, "Done listing")
        self.assertIn("TOOL_OUTPUT_CANARY", fake.prompts[1])
        self.assertIn("Tool:", fake.prompts[1])

    def test_changed_history_or_model_goes_cold(self):
        fake1 = _MultiTurnACP(["one"])
        history = [{"role": "user", "content": "hi"}]
        self._client(fake1.proc).chat.completions.create(model="gemini-4-neon", messages=history)

        fake2 = _MultiTurnACP(["two"])
        compressed = [{"role": "user", "content": "SUMMARY of earlier chat"}, {"role": "assistant", "content": "one"},
                      {"role": "user", "content": "more"}]
        self._client(fake2.proc).chat.completions.create(model="gemini-4-neon", messages=compressed)
        self.assertEqual(fake2.methods.count("session/new"), 1)
        self.assertIn("SUMMARY", fake2.prompts[0])

        fake3 = _MultiTurnACP(["three"])
        continued = [*history, {"role": "assistant", "content": "one"}, {"role": "user", "content": "more"}]
        self._client(fake3.proc).chat.completions.create(model="gemini-3.8-flash", messages=continued)
        self.assertEqual(fake3.methods.count("session/new"), 1)  # different model -> different warm key
        self.assertEqual(self.warm.POOL.checkout("no-such-key", continued)[2], "miss:other-config(idle=2)")
        self.assertLessEqual(self.warm.POOL.idle_count(), 2)

    def test_disabled_capacity_and_eviction(self):
        import os

        with mock.patch.dict(os.environ, {"HERMES_ANTIGRAVITY_ACP_WARM_SESSIONS": "0"}):
            fake = _MultiTurnACP(["x"])
            self._client(fake.proc).chat.completions.create(model="gemini-4-neon", messages=[{"role": "user", "content": "a"}])
            self.assertTrue(fake.proc.terminated)
            self.assertEqual(self.warm.POOL.idle_count(), 0)

        with mock.patch.dict(os.environ, {"HERMES_ANTIGRAVITY_ACP_WARM_SESSIONS": "1"}):
            fake_a = _MultiTurnACP(["a"])
            self._client(fake_a.proc).chat.completions.create(model="gemini-4-neon", messages=[{"role": "user", "content": "a"}])
            fake_b = _MultiTurnACP(["b"])
            self._client(fake_b.proc).chat.completions.create(model="gemini-4-neon", messages=[{"role": "user", "content": "b"}])
            self.assertTrue(fake_a.proc.terminated)
            self.assertFalse(fake_b.proc.terminated)
            self.assertEqual(self.warm.POOL.idle_count(), 1)

    def test_client_close_keeps_parked_session_and_errors_discard_it(self):
        fake = _MultiTurnACP(["Hello!", "\u26a0 RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota)."])
        fake_usage_none = fake
        client = self._client(fake.proc)
        history = [{"role": "user", "content": "hi"}]
        client.chat.completions.create(model="gemini-4-neon", messages=history)
        client.close()
        self.assertFalse(fake.proc.terminated)
        self.assertEqual(self.warm.POOL.idle_count(), 1)

        fake_usage_none.usage = None  # agy's error-as-reply carries no usage
        from antigravity_acp.client import AntigravityACPError

        history += [{"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "again"}]
        with self.assertLogs("antigravity_acp.client", level="WARNING"):
            with self.assertRaises(AntigravityACPError):
                self._client(None).chat.completions.create(model="gemini-4-neon", messages=history)
        self.assertTrue(fake.proc.terminated)
        self.assertEqual(self.warm.POOL.idle_count(), 0)


class ClientProtocolTests(unittest.TestCase):
    """Mocked ACP protocol tests for ``AntigravityACPClient``."""

    @classmethod
    def setUpClass(cls):
        _load_plugin_package()
        from antigravity_acp.client import AntigravityACPClient

        cls.AntigravityACPClient = AntigravityACPClient

    def setUp(self):
        self.AntigravityACPClient.clear_caches()

    def tearDown(self):
        self.AntigravityACPClient.clear_caches()

    def _make_client_with_fake_proc(self, fake_proc: _FakeACPProcess):
        client = self.AntigravityACPClient(command="agy", args=["acp", "--stdio"])
        patcher = mock.patch.object(client, "_spawn", return_value=fake_proc)
        patcher.start()
        self.addCleanup(patcher.stop)
        return client

    def test_set_config_options_usage_context_size_images_and_permission_cancel_non_streaming(self):
        session_payload = _sample_session_payload()
        captured_prompt_params: list[dict] = []
        captured_config_calls: list[dict] = []

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
            elif method == "session/new":
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                captured_config_calls.append(msg["params"])
                # Return updated configOptions reflecting the selected model's supported thought levels (low, medium, high)
                updated_opts = [
                    session_payload["configOptions"][0],
                    {
                        "id": "thought_level",
                        "category": "thought_level",
                        "currentValue": "high",
                        "options": [
                            {"value": "low", "name": "Low"},
                            {"value": "medium", "name": "Medium"},
                            {"value": "high", "name": "High"},
                        ],
                    },
                ]
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": updated_opts}})
            elif method == "session/prompt":
                captured_prompt_params.append(msg["params"])
                # Server emits a permission request (must be cancelled by client!), usage_update, thought & message chunks
                emit({
                    "jsonrpc": "2.0",
                    "id": "perm-1",
                    "method": "session/request_permission",
                    "params": {"sessionId": "sess-123", "toolCall": {"title": "Run shell"}},
                })
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "usage_update", "size": 200000, "used": 42},
                    },
                })
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "Thinking..."}},
                    },
                })
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "PONG"}},
                    },
                })
                emit({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {
                            "inputTokens": 120,
                            "outputTokens": 18,
                            "totalTokens": 150,
                            "cachedReadTokens": 30,
                            "thoughtTokens": 12,
                        },
                    },
                })

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
                ],
            }
        ]
        # Request claude-opus-5-5 with xhigh effort -> should clamp thought_level to "high"
        completion = client.chat.completions.create(
            model="claude-opus-5-5",
            messages=messages,
            reasoning_effort="xhigh",
            stream=False,
        )

        # 1. Verify config options: model + clamped thought_level
        self.assertEqual(
            captured_config_calls,
            [
                {"sessionId": "sess-123", "configId": "model", "value": "claude-opus-5-5"},
                {"sessionId": "sess-123", "configId": "thought_level", "value": "high"},
            ],
        )

        # 2. Verify image prompt block forwarded
        self.assertEqual(len(captured_prompt_params), 1)
        blocks = captured_prompt_params[0]["prompt"]
        self.assertEqual(blocks[0]["type"], "text")
        self.assertEqual(blocks[1], {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"})

        # 3. Verify permission request was cancelled (never auto-approved)
        self.assertEqual(
            fake_proc.client_responses,
            [{"jsonrpc": "2.0", "id": "perm-1", "result": {"outcome": {"outcome": "cancelled"}}}],
        )

        # 4. Verify response text, reasoning, and real usage fields
        self.assertEqual(completion.choices[0].message.content, "PONG")
        self.assertEqual(completion.choices[0].message.reasoning, "Thinking...")
        self.assertEqual(completion.usage.prompt_tokens, 120)
        self.assertEqual(completion.usage.completion_tokens, 18)
        self.assertEqual(completion.usage.total_tokens, 150)
        self.assertEqual(completion.usage.prompt_tokens_details.cached_tokens, 30)
        self.assertEqual(completion.usage.completion_tokens_details.reasoning_tokens, 12)

        # 5. Verify usage_update.size cached as model context length & local totals updated
        self.assertEqual(self.AntigravityACPClient.get_cached_context_length("claude-opus-5-5"), 200000)
        self.assertEqual(self.AntigravityACPClient.get_cached_context_length("claude-opus-5-5-high"), 200000)
        totals = self.AntigravityACPClient.get_local_usage_totals()
        self.assertEqual(totals["requests"], 1)
        self.assertEqual(totals["input_tokens"], 120)
        self.assertEqual(totals["output_tokens"], 18)
        self.assertEqual(totals["cached_tokens"], 30)
        self.assertEqual(totals["thought_tokens"], 12)
        self.assertEqual(totals["total_tokens"], 150)

    def test_streaming_populates_usage_on_final_chunk(self):
        session_payload = _sample_session_payload()

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
            elif method == "session/new":
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})
            elif method == "session/prompt":
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "PONG"}},
                    },
                })
                emit({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "stopReason": "end_turn",
                        "usage": {
                            "inputTokens": 55,
                            "outputTokens": 7,
                            "totalTokens": 62,
                            "cachedReadTokens": 10,
                            "thoughtTokens": 4,
                        },
                    },
                })

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        chunks = list(
            client.chat.completions.create(
                model="gemini-3.8-flash",
                messages=[{"role": "user", "content": "Say PONG"}],
                extra_body={"reasoning": {"effort": "low"}},
                stream=True,
            )
        )

        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].choices[0].delta.content, "PONG")
        final_usage = chunks[-1].usage
        self.assertEqual(final_usage.prompt_tokens, 55)
        self.assertEqual(final_usage.completion_tokens, 7)
        self.assertEqual(final_usage.total_tokens, 62)
        self.assertEqual(final_usage.prompt_tokens_details.cached_tokens, 10)
        self.assertEqual(final_usage.completion_tokens_details.reasoning_tokens, 4)

    def test_cancel_sets_event_and_aborts_cleanly(self):
        client = self.AntigravityACPClient(command="agy", args=["acp", "--stdio"])
        fake_proc = _FakeACPProcess(lambda *a: None)
        with client._active_process_lock:
            client._active_processes.add(fake_proc)

        client.cancel()
        self.assertTrue(client._cancelled.is_set())
        self.assertTrue(client.is_closed)
        self.assertTrue(fake_proc.terminated)

        # Calling _spawn after cancel must abort cleanly
        with mock.patch("agent.acp_client.ACPClient._spawn", return_value=fake_proc):
            with self.assertRaises(RuntimeError) as ctx:
                client._spawn()
        self.assertIn("cancelled", str(ctx.exception).lower())

        # Cancelling mid-_spawn (simulated by cancel() during super()._spawn()) must terminate the new process
        client2 = self.AntigravityACPClient(command="agy", args=["acp", "--stdio"])
        spawned_proc = _FakeACPProcess(lambda *a: None)

        def fake_super_spawn():
            client2._cancelled.set()
            return spawned_proc

        with mock.patch("agent.acp_client.ACPClient._spawn", side_effect=fake_super_spawn):
            with self.assertRaises(RuntimeError):
                client2._spawn()
        self.assertTrue(spawned_proc.terminated)

    def test_session_prompt_quota_error_surfaces_rpc_data(self):
        session_payload = _sample_session_payload()
        rpc_error = _google_quota_rpc_error("QUOTA_EXHAUSTED", reset_delay="2h")

        def handler(msg, emit, proc):
            method = msg["method"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1}})
            elif method == "session/new":
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": session_payload})
            elif method == "session/prompt":
                emit({"jsonrpc": "2.0", "id": msg["id"], "error": rpc_error})
            else:
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {}})

        from antigravity_acp.client import AntigravityACPError

        client = self._make_client_with_fake_proc(_FakeACPProcess(handler))
        with self.assertLogs("antigravity_acp.client", level="WARNING"):
            with self.assertRaises(AntigravityACPError) as ctx:
                client.chat.completions.create(
                    model="antigravity-acp/gemini-4-neon",
                    messages=[{"role": "user", "content": "hi"}],
                    timeout=10,
                )
        exc = ctx.exception
        text = str(exc)
        self.assertIn("session/prompt failed", text)
        self.assertIn("code=-32603", text)
        self.assertIn("reason=QUOTA_EXHAUSTED", text)
        self.assertIn("retry in 2h", text)
        self.assertIn("kind=hard", text)
        self.assertIn("data=", text)
        self.assertEqual(exc.status_code, 429)
        self.assertEqual(exc.quota_kind, "hard")
        self.assertEqual(exc.rpc_code, -32603)
        self.assertEqual(exc.body["error"]["retry_after"], 7200.0)

    def test_call_trace_logs_agy_tool_use_and_permission_denials(self):
        session_payload = _sample_session_payload()

        def handler(msg, emit, proc):
            method = msg["method"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1}})
            elif method == "session/new":
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": session_payload})
            elif method == "session/prompt":
                sid = msg["params"]["sessionId"]
                emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {
                    "sessionUpdate": "tool_call", "toolCallId": "t1", "title": "run_command: ls ~", "kind": "execute", "status": "pending"}}})
                emit({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
                    "sessionId": sid, "toolCall": {"toolCallId": "t1", "title": "run_command: ls ~"}, "options": []}})
                emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {
                    "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "I could not run that command."}}}})
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn", "usage": {"inputTokens": 5, "outputTokens": 2}}})
            else:
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {}})

        client = self._make_client_with_fake_proc(_FakeACPProcess(handler))
        with self.assertLogs("antigravity_acp.client", level="WARNING") as logs:
            client.chat.completions.create(
                model="gemini-4-neon", messages=[{"role": "user", "content": "hi"}], timeout=10
            )
        line = next(rec for rec in logs.output if "Antigravity ACP call:" in rec)
        self.assertNotIn("child(", line)  # fake process has no pid
        self.assertIn("agy_tools=[run_command: ls ~[pending]]", line)
        self.assertIn("permissions_denied=1[run_command: ls ~]", line)
        self.assertIn("stop=end_turn", line)
        self.assertIn("session/prompt=", line)
        self.assertIn("tool_call:1", line)
        self.assertIn("'I could not run that command.'", line)

    def _reply_handler(self, reply_text: str, *, usage: dict | None):
        session_payload = _sample_session_payload()

        def handler(msg, emit, proc):
            method = msg["method"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 1}})
            elif method == "session/new":
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": session_payload})
            elif method == "session/prompt":
                emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "sess-123", "update": {
                    "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply_text}}}})
                result = {"stopReason": "end_turn", **({"usage": usage} if usage else {})}
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": result})
            else:
                emit({"jsonrpc": "2.0", "id": msg["id"], "result": {}})

        return handler

    def test_agy_error_reply_text_becomes_classified_429(self):
        from agent.error_classifier import FailoverReason, classify_api_error
        from antigravity_acp import profile as profile_mod
        from antigravity_acp.client import AntigravityACPError

        reply = "\u26a0 RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota)."
        client = self._make_client_with_fake_proc(_FakeACPProcess(self._reply_handler(reply, usage=None)))
        with self.assertLogs("antigravity_acp.client", level="WARNING"):
            with self.assertRaises(AntigravityACPError) as ctx:
                client.chat.completions.create(
                    model="gemini-4-neon", messages=[{"role": "user", "content": "hi"}], timeout=10
                )
        exc = ctx.exception
        self.assertEqual(exc.status_code, 429)
        self.assertEqual(exc.quota_kind, "hard")
        self.assertIn("RESOURCE_EXHAUSTED", str(exc))
        with mock.patch("providers.get_provider_profile", return_value=profile_mod.ANTIGRAVITY_ACP_PROFILE):
            verdict = classify_api_error(exc, provider="antigravity-acp", model="gemini-4-neon")
        self.assertEqual(verdict.reason, FailoverReason.billing)
        self.assertFalse(verdict.retryable)
        self.assertTrue(verdict.should_fallback)

    def test_agy_non_quota_error_reply_keeps_http_status(self):
        from antigravity_acp.client import AntigravityACPError

        reply = "\u26a0 UNAVAILABLE (code 503): The service is currently unavailable."
        client = self._make_client_with_fake_proc(_FakeACPProcess(self._reply_handler(reply, usage=None)))
        with self.assertLogs("antigravity_acp.client", level="WARNING"):
            with self.assertRaises(AntigravityACPError) as ctx:
                client.chat.completions.create(
                    model="gemini-4-neon", messages=[{"role": "user", "content": "hi"}], timeout=10
                )
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertIsNone(ctx.exception.quota_kind)

    def test_normal_replies_resembling_errors_are_not_converted(self):
        # With usage present the model really answered, even if it quotes an error string.
        quoted = "\u26a0 RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota)."
        client = self._make_client_with_fake_proc(
            _FakeACPProcess(self._reply_handler(quoted, usage={"inputTokens": 10, "outputTokens": 20}))
        )
        result = client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "what does that error mean?"}], timeout=10
        )
        self.assertEqual(result.choices[0].message.content, quoted)

        client2 = self._make_client_with_fake_proc(
            _FakeACPProcess(self._reply_handler("A 429 (code 429): means slow down.", usage=None))
        )
        result2 = client2.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "hi"}], timeout=10
        )
        self.assertIn("slow down", result2.choices[0].message.content)

    def test_trace_child_reports_env_names_not_values(self):
        import os
        import subprocess
        import tempfile

        client = self.AntigravityACPClient(command="sleep", args=["5"])
        client._call_state.trace = client._new_trace("m")
        env = {**os.environ, "ANTIGRAVITY_PROBE_FLAG": "secret-value", "HOME": "/tmp/fakehome"}
        proc = subprocess.Popen(["sleep", "5"], env=env)
        try:
            client._trace_child(proc)
        finally:
            proc.kill()
            proc.wait()
        child = client._call_state.trace["child"]
        self.assertIn("ANTIGRAVITY_PROBE_FLAG", child["auth_env"])
        self.assertEqual(child["home"], "/tmp/fakehome")
        self.assertNotIn("secret-value", json.dumps(child))

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HERMES_ANTIGRAVITY_ACP_DUMP_DIR": tmp}):
                with self.assertLogs("antigravity_acp.client", level="WARNING"):
                    client._dump_failed_request("SYS", "PROMPT")
            with open(os.path.join(tmp, "last-error-system-append.txt"), encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "SYS")

    def test_request_error_truncates_large_data(self):
        client = self.AntigravityACPClient(command="agy", args=["acp", "--stdio"])
        text = client._request_error("session/prompt", {"code": -32603, "message": "boom", "data": "x" * 10_000})
        self.assertIn("...(truncated)", text)
        self.assertLess(len(text), 2_500)

    def test_early_exit_error_guidance(self):
        client = self.AntigravityACPClient(command="agy", args=["acp", "--stdio"])

        auth_msg = client.early_exit_error("Error: user is not logged in / authentication required")
        self.assertIsNotNone(auth_msg)
        self.assertIn("agy acp --login", auth_msg)

        subcmd_msg = client.early_exit_error("error: unknown subcommand 'acp'")
        self.assertIsNotNone(subcmd_msg)
        self.assertIn("agy update", subcmd_msg)

        self.assertIsNone(client.early_exit_error("some unrelated warning"))

    def test_system_prompt_and_tools_travel_via_session_new_meta(self):
        session_payload = _sample_session_payload()
        captured_session_params: list[dict] = []
        captured_prompt_params: list[dict] = []

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {"_meta": {"antigravity": {"systemPrompt": {"append": True}}}},
                    },
                })
            elif method == "session/new":
                captured_session_params.append(msg["params"])
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})
            elif method == "session/prompt":
                captured_prompt_params.append(msg["params"])
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK"}},
                    },
                })
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12}}})

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        tools = [{
            "type": "function",
            "function": {
                "name": "set_model",
                "description": "Change global model",
                "parameters": {"type": "object", "properties": {"model": {"type": "string"}}},
            },
        }]
        messages = [
            {"role": "system", "content": "LONG_MEMORY_HEADER " + ("M" * 5000)},
            {"role": "user", "content": "Switch model to gemini-4-hydrogen"},
        ]

        import os

        with mock.patch.dict(os.environ, {"HERMES_ANTIGRAVITY_ACP_SYSTEM_PROMPT_MODE": "append"}):
            completion = client.chat.completions.create(model="gemini-4-neon", messages=messages, tools=tools)
        self.assertEqual(completion.choices[0].message.content, "OK")
        self.assertEqual(len(captured_session_params), 1)
        sys_append = captured_session_params[0]["_meta"]["antigravity"]["systemPrompt"]["append"]
        self.assertIn("LONG_MEMORY_HEADER", sys_append)
        self.assertIn("set_model", sys_append)
        self.assertIn("<tool_call>", sys_append)

        prompt_text = captured_prompt_params[0]["prompt"][0]["text"]
        self.assertIn("Switch model to gemini-4-hydrogen", prompt_text)
        self.assertNotIn("LONG_MEMORY_HEADER", prompt_text)
        self.assertNotIn("set_model", prompt_text)

    def test_large_memory_and_history_spill_into_system_prompt_under_limit(self):
        session_payload = _sample_session_payload()
        captured_session_params: list[dict] = []
        captured_prompt_params: list[dict] = []

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {"_meta": {"antigravity": {"systemPrompt": {"append": True}}}},
                    },
                })
            elif method == "session/new":
                captured_session_params.append(msg["params"])
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})
            elif method == "session/prompt":
                captured_prompt_params.append(msg["params"])
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "DONE"}},
                    },
                })
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 500, "outputTokens": 2, "totalTokens": 502}}})

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        messages = [
            {"role": "system", "content": "SYS_MEMORY " + ("X" * 230_000)},
            {"role": "user", "content": "OLD_TURN_1 " + ("Y" * 110_000)},
            {"role": "assistant", "content": "OLD_TURN_2 " + ("Z" * 170_000)},
            {"role": "user", "content": "LATEST_USER_REQUEST_CANARY"},
        ]

        completion = client.chat.completions.create(model="gemini-4-neon", messages=messages)
        self.assertEqual(completion.choices[0].message.content, "DONE")

        prompt_text = captured_prompt_params[0]["prompt"][0]["text"]
        self.assertLessEqual(len(prompt_text.encode("utf-8")), 160_000)
        self.assertIn("LATEST_USER_REQUEST_CANARY", prompt_text)
        self.assertNotIn("OLD_TURN_1", prompt_text)

        sys_append = captured_session_params[0]["_meta"]["antigravity"]["systemPrompt"]["append"]
        self.assertIn("SYS_MEMORY", sys_append)
        self.assertIn("OLD_TURN_1", sys_append)
        self.assertIn("OLD_TURN_2", sys_append)

    def test_oversized_single_user_message_splits_under_prompt_limit(self):
        session_payload = _sample_session_payload()
        captured_session_params: list[dict] = []
        captured_prompt_params: list[dict] = []

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {"_meta": {"antigravity": {"systemPrompt": {"append": True}}}},
                    },
                })
            elif method == "session/new":
                captured_session_params.append(msg["params"])
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})
            elif method == "session/prompt":
                captured_prompt_params.append(msg["params"])
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "SPLIT_OK"}},
                    },
                })
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 400, "outputTokens": 2, "totalTokens": 402}}})

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        big_user_msg = "HEAD_MARKER " + ("U" * 210_000) + " TAIL_MARKER"
        completion = client.chat.completions.create(
            model="gemini-4-neon",
            messages=[{"role": "user", "content": big_user_msg}],
        )
        self.assertEqual(completion.choices[0].message.content, "SPLIT_OK")

        prompt_text = captured_prompt_params[0]["prompt"][0]["text"]
        self.assertLessEqual(len(prompt_text.encode("utf-8")), 160_000)
        self.assertIn("TAIL_MARKER", prompt_text)

        sys_append = captured_session_params[0]["_meta"]["antigravity"]["systemPrompt"]["append"]
        self.assertIn("HEAD_MARKER", sys_append)

    def _capture_handler(self, captured_session_params: list, captured_prompt_params: list):
        session_payload = _sample_session_payload()

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {
                    "protocolVersion": 1,
                    "agentCapabilities": {"_meta": {"antigravity": {"systemPrompt": {"append": True}}}},
                }})
            elif method == "session/new":
                captured_session_params.append(msg["params"])
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/prompt":
                captured_prompt_params.append(msg["params"])
                emit({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "sess-123", "update": {
                    "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "OK"}}}})
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}}})
            else:
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})

        return handler

    def test_default_mode_sends_system_and_tools_in_prompt_not_meta(self):
        sessions: list[dict] = []
        prompts: list[dict] = []
        client = self._make_client_with_fake_proc(_FakeACPProcess(self._capture_handler(sessions, prompts)))
        tools = [{"type": "function", "function": {"name": "set_model", "description": "d", "parameters": {}}}]
        client.chat.completions.create(
            model="gemini-4-neon",
            messages=[
                {"role": "system", "content": "# Finishing the job\nKeep working until you have exercised the code."},
                {"role": "user", "content": "USER_CANARY"},
            ],
            tools=tools,
        )
        self.assertNotIn("_meta", sessions[0])
        prompt_text = prompts[0]["prompt"][0]["text"]
        self.assertTrue(prompt_text.startswith("System instructions:"))
        self.assertIn("# Finishing the job", prompt_text)
        self.assertIn("set_model", prompt_text)
        self.assertIn("<tool_call>", prompt_text)
        self.assertLess(prompt_text.index("set_model"), prompt_text.index("USER_CANARY"))
        self.assertTrue(prompt_text.rstrip().endswith("Continue the conversation from the latest user request."))

    def test_default_mode_spills_only_old_history_to_meta(self):
        sessions: list[dict] = []
        prompts: list[dict] = []
        client = self._make_client_with_fake_proc(_FakeACPProcess(self._capture_handler(sessions, prompts)))
        with self.assertLogs("antigravity_acp.client", level="WARNING") as logs:
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "SYS_RULES " + ("s" * 20_000)},
                    {"role": "user", "content": "OLD_TURN " + ("o" * 150_000)},
                    {"role": "user", "content": "LATEST_CANARY"},
                ],
            )
        self.assertTrue(any("older history" in line for line in logs.output))
        prompt_text = prompts[0]["prompt"][0]["text"]
        self.assertLessEqual(len(prompt_text.encode("utf-8")), 160_000)
        self.assertIn("SYS_RULES", prompt_text)
        self.assertIn("LATEST_CANARY", prompt_text)
        self.assertNotIn("OLD_TURN", prompt_text)
        sys_append = sessions[0]["_meta"]["antigravity"]["systemPrompt"]["append"]
        self.assertIn("OLD_TURN", sys_append)
        self.assertNotIn("SYS_RULES", sys_append)

    def test_assistant_tool_calls_and_tool_results_are_rendered(self):
        messages = [
            {"role": "system", "content": "System rules"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                    }
                ],
            },
            {"role": "tool", "name": "read_file", "tool_call_id": "call_abc", "content": "print(123)"},
            {"role": "user", "content": "Summarize"},
        ]
        sys_append, user_prompt = self.AntigravityACPClient._split_prompt_payload(
            messages, tools=None, tool_choice=None, system_in_prompt=False
        )
        self.assertIn("System rules", sys_append)
        self.assertIn("<tool_call>", user_prompt)
        self.assertIn("read_file", user_prompt)
        self.assertIn("call_abc", user_prompt)
        self.assertIn("print(123)", user_prompt)
        self.assertIn("Summarize", user_prompt)

    def test_fallback_when_server_lacks_system_prompt_append_capability(self):
        session_payload = _sample_session_payload()
        captured_session_params: list[dict] = []
        captured_prompt_params: list[dict] = []

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}})
            elif method == "session/new":
                captured_session_params.append(msg["params"])
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})
            elif method == "session/prompt":
                captured_prompt_params.append(msg["params"])
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "FALLBACK_OK"}},
                    },
                })
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 20, "outputTokens": 2, "totalTokens": 22}}})

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        completion = client.chat.completions.create(
            model="gemini-4-neon",
            messages=[
                {"role": "system", "content": "FALLBACK_SYS_CONTENT"},
                {"role": "user", "content": "Hello"},
            ],
        )
        self.assertEqual(completion.choices[0].message.content, "FALLBACK_OK")
        self.assertNotIn("_meta", captured_session_params[0])
        prompt_text = captured_prompt_params[0]["prompt"][0]["text"]
        self.assertIn("FALLBACK_SYS_CONTENT", prompt_text)
        self.assertIn("Hello", prompt_text)

    def test_prefixed_model_id_selects_expected_acp_model(self):
        session_payload = _sample_session_payload()
        session_payload["configOptions"][0]["options"].append(
            {"value": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen"}
        )
        captured_config_calls: list[dict] = []

        def handler(msg, emit, proc):
            method = msg["method"]
            req_id = msg["id"]
            if method == "initialize":
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
            elif method == "session/new":
                emit({"jsonrpc": "2.0", "id": req_id, "result": session_payload})
            elif method == "session/set_config_option":
                captured_config_calls.append(msg["params"])
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": session_payload["configOptions"]}})
            elif method == "session/prompt":
                emit({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": "sess-123",
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "HYDROGEN_OK"}},
                    },
                })
                emit({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn", "usage": {"inputTokens": 15, "outputTokens": 2, "totalTokens": 17}}})

        fake_proc = _FakeACPProcess(handler)
        client = self._make_client_with_fake_proc(fake_proc)

        completion = client.chat.completions.create(
            model="antigravity-acp/gemini-4-hydrogen",
            messages=[{"role": "user", "content": "Hi"}],
        )
        self.assertEqual(completion.choices[0].message.content, "HYDROGEN_OK")
        self.assertEqual(
            captured_config_calls,
            [{"sessionId": "sess-123", "configId": "model", "value": "gemini-4-hydrogen"}],
        )


class ProfileTests(unittest.TestCase):
    """Tests for ``AntigravityACPProfile`` and error classification in ``profile.py``."""

    @classmethod
    def setUpClass(cls):
        _load_plugin_package()
        from antigravity_acp import profile as profile_mod
        from antigravity_acp.client import AntigravityACPClient

        cls.profile_mod = profile_mod
        cls.profile = profile_mod.ANTIGRAVITY_ACP_PROFILE
        cls.AntigravityACPClient = AntigravityACPClient

    def setUp(self):
        self.AntigravityACPClient.clear_caches()

    def tearDown(self):
        self.AntigravityACPClient.clear_caches()

    def test_setup_status_missing_cli_unauthenticated_and_authenticated(self):
        from hermes_cli.auth_constants import AuthError

        # 1. Missing CLI (AuthError)
        with mock.patch(
            "hermes_cli.auth.resolve_external_process_provider_credentials",
            side_effect=AuthError("agy CLI not found"),
        ):
            status = self.profile.setup_status()
        self.assertFalse(status["available"])
        self.assertFalse(status["logged_in"])
        self.assertIsNone(status["login_command"])
        self.assertIn("agy CLI not found", status["detail"])

        # 2. Unauthenticated (-32000)
        fake_client_unauth = mock.Mock()
        fake_client_unauth.probe_session.side_effect = RuntimeError(
            "Antigravity ACP session/new failed: (-32000) Authentication required"
        )
        with (
            mock.patch(
                "hermes_cli.auth.resolve_external_process_provider_credentials",
                return_value={"command": "/usr/local/bin/agy", "args": ["acp", "--stdio"]},
            ),
            mock.patch.object(self.profile, "create_client", return_value=fake_client_unauth),
        ):
            status = self.profile.setup_status()
        self.assertTrue(status["available"])
        self.assertFalse(status["logged_in"])
        self.assertEqual(status["login_command"], ["/usr/local/bin/agy", "acp", "--login"])

        # 3. Authenticated tier response
        fake_client_ok = mock.Mock()
        fake_client_ok.probe_session.return_value = {
            "models": [{"id": "gemini-4-neon", "label": "Gemini 4 Neon", "note": ""}],
            "model_ids": ["gemini-4-neon", "gemini-3.8-flash"],
            "tier": {"id": "g1-pro-tier", "name": "Google AI Pro"},
        }
        with (
            mock.patch(
                "hermes_cli.auth.resolve_external_process_provider_credentials",
                return_value={"command": "agy", "args": ["acp", "--stdio"]},
            ),
            mock.patch.object(self.profile, "create_client", return_value=fake_client_ok),
        ):
            status = self.profile.setup_status()
        self.assertTrue(status["available"])
        self.assertTrue(status["logged_in"])
        self.assertEqual(status["plan"], "Google AI Pro")
        self.assertIn("2 models", status["detail"])

    def test_discover_models_and_fetch_models_consistency_and_fallback(self):
        fake_client = mock.Mock()
        fake_client.probe_session.return_value = {
            "models": [
                {"id": "gemini-4-neon", "label": "Gemini 4 Neon", "note": "efforts: low/medium/high/xhigh"},
                {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash", "note": "efforts: low/medium/high"},
            ],
            "model_ids": ["gemini-4-neon", "gemini-3.8-flash"],
            "thought_levels_by_model": {
                "gemini-4-neon": ("low", "medium", "high", "xhigh"),
                "gemini-3.8-flash": ("low", "medium", "high"),
            },
            "tier": {"id": "g1-pro-tier", "name": "Google AI Pro"},
        }
        with mock.patch.object(self.profile, "create_client", return_value=fake_client):
            discovered = self.profile.discover_models()
            fetched = self.profile.fetch_models()

        self.assertIsNotNone(discovered)
        self.assertEqual([row["id"] for row in discovered], fetched)
        self.assertEqual(fetched, ["gemini-4-neon", "gemini-3.8-flash"])

        # Fallback returns None on error
        broken_client = mock.Mock()
        broken_client.probe_session.side_effect = RuntimeError("cli crashed")
        with mock.patch.object(self.profile, "create_client", return_value=broken_client):
            self.assertIsNone(self.profile.discover_models())
            self.assertIsNone(self.profile.fetch_models())

    def test_fetch_account_usage_returns_snapshot_without_fabricated_percentages(self):
        from agent.account_usage import AccountUsageSnapshot

        with self.AntigravityACPClient._state_lock:
            self.AntigravityACPClient._cached_session_info = {
                "models": [{"id": "gemini-4-neon", "label": "Gemini 4 Neon", "note": ""}],
                "model_ids": ["gemini-4-neon", "gemini-3.8-flash"],
                "tier": {"id": "g1-pro-tier", "name": "Google AI Pro"},
            }
            self.AntigravityACPClient._cached_session_at = sys.modules["time"].monotonic()
            self.AntigravityACPClient._local_usage.update(
                {
                    "requests": 2,
                    "input_tokens": 100,
                    "output_tokens": 25,
                    "cached_tokens": 10,
                    "thought_tokens": 5,
                    "total_tokens": 130,
                }
            )

        snapshot = self.profile.fetch_account_usage()
        self.assertIsInstance(snapshot, AccountUsageSnapshot)
        self.assertEqual(snapshot.provider, "antigravity-acp")
        self.assertEqual(snapshot.plan, "Google AI Pro")
        self.assertEqual(snapshot.windows, ())  # No fabricated percentages
        joined_details = "\n".join(snapshot.details)
        self.assertIn("g1-pro-tier", joined_details)
        self.assertIn("Models available: 2", joined_details)
        self.assertIn("2 request(s)", joined_details)
        self.assertIn("130 tokens", joined_details)

    def test_build_api_kwargs_extras_forwarding(self):
        self.assertEqual(
            self.profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "HIGH"}),
            ({}, {"reasoning_effort": "high"}),
        )
        self.assertEqual(
            self.profile.build_api_kwargs_extras(reasoning_config={"enabled": False, "effort": "high"}),
            ({}, {}),
        )
        self.assertEqual(
            self.profile.build_api_kwargs_extras(reasoning_config=None),
            ({}, {}),
        )

    def test_classify_api_error_auth_and_rate_limit(self):
        auth_res = self.profile.classify_api_error(
            RuntimeError("fail"), message="Session failed: -32000 unauthenticated"
        )
        self.assertEqual(auth_res, {"reason": "auth", "retryable": False, "should_fallback": True})

        quota_res = self.profile.classify_api_error(
            RuntimeError("fail"), message="HTTP 429 RESOURCE_EXHAUSTED quota exceeded"
        )
        self.assertEqual(quota_res["reason"], "rate_limit")
        self.assertTrue(quota_res["retryable"])
        self.assertTrue(quota_res["should_fallback"])
        self.assertEqual(quota_res["error_context"]["antigravity_quota_kind"], "rate")

        self.assertIsNone(self.profile.classify_api_error(RuntimeError("fail"), message="network reset"))

    def test_classify_hard_quota_capacity_and_short_throttle(self):
        from antigravity_acp.client import AntigravityACPError

        hard_err = AntigravityACPError(
            "Antigravity ACP session/prompt failed",
            method="session/prompt",
            error=_google_quota_rpc_error("QUOTA_EXHAUSTED", reset_delay="3h2m1s"),
        )
        hard = self.profile.classify_api_error(hard_err, status_code=hard_err.status_code, message=str(hard_err))
        self.assertEqual(hard["reason"], "billing")
        self.assertFalse(hard["retryable"])
        self.assertTrue(hard["should_fallback"])
        self.assertTrue(hard["error_context"]["quota_exhausted"])
        self.assertGreater(hard["error_context"]["reset_at"], 0)
        self.assertGreater(hard["error_context"]["retry_after"], 3 * 3600)

        daily = self.profile.classify_api_error(
            RuntimeError("x"),
            message="429 Quota exceeded for quota metric 'Generate requests' and limit 'GenerateRequestsPerDayPerProject'",
        )
        self.assertEqual(daily["reason"], "billing")

        capacity = self.profile.classify_api_error(
            RuntimeError("x"), message="429 RESOURCE_EXHAUSTED: No capacity available for model gemini-4-hydrogen"
        )
        self.assertEqual(capacity["reason"], "overloaded")
        self.assertTrue(capacity["retryable"])

        short_err = AntigravityACPError(
            "Antigravity ACP session/prompt failed",
            method="session/prompt",
            error=_google_quota_rpc_error("RATE_LIMIT_EXCEEDED", retry_delay="12s"),
        )
        short = self.profile.classify_api_error(short_err, status_code=429, message=str(short_err))
        self.assertEqual(short["reason"], "rate_limit")
        self.assertTrue(short["retryable"])
        self.assertAlmostEqual(short["error_context"]["retry_after"], 12.0)

        long_wait = AntigravityACPError(
            "Antigravity ACP session/prompt failed",
            method="session/prompt",
            error=_google_quota_rpc_error("RATE_LIMIT_EXCEEDED", retry_delay="900s"),
        )
        self.assertEqual(self.profile.classify_api_error(long_wait, status_code=429)["reason"], "billing")

        # A quota message mentioning OAuth must not be misread as an auth failure.
        oauth_quota = self.profile.classify_api_error(
            RuntimeError("x"), message="oauth client quota: You have exhausted your capacity on this model."
        )
        self.assertEqual(oauth_quota["reason"], "billing")

    def test_hermes_classifier_routes_hard_quota_to_immediate_fallback(self):
        from agent.error_classifier import FailoverReason, classify_api_error
        from antigravity_acp.client import AntigravityACPError

        err = AntigravityACPError(
            "Antigravity ACP session/prompt failed",
            method="session/prompt",
            error=_google_quota_rpc_error("QUOTA_EXHAUSTED", reset_delay="45m"),
        )
        with mock.patch("providers.get_provider_profile", return_value=self.profile):
            verdict = classify_api_error(err, provider="antigravity-acp", model="gemini-4-hydrogen")
        self.assertEqual(verdict.reason, FailoverReason.billing)
        self.assertFalse(verdict.retryable)
        self.assertTrue(verdict.should_fallback)
        self.assertIn("reset_at", verdict.error_context)

    def test_supported_efforts_context_length_and_cache_invalidation(self):
        self.assertEqual(self.profile.supported_reasoning_efforts("gemini-4-neon"), ("low", "medium", "high", "xhigh"))
        self.assertEqual(self.profile.supported_reasoning_efforts("gemini-4-neon-high"), ("low", "medium", "high", "xhigh"))
        self.assertEqual(self.profile.supported_reasoning_efforts("gpt-oss-120b-medium"), ())
        self.assertIsNone(self.profile.supported_reasoning_efforts(""))

        self.assertEqual(self.profile.get_model_context_length("claude-opus-5-5"), 200_000)
        self.assertEqual(self.profile.get_model_context_length("claude-opus-5-5-high"), 200_000)
        self.assertEqual(self.profile.get_model_context_length("gpt-oss-120b-medium"), 131_072)

        with self.AntigravityACPClient._state_lock:
            self.AntigravityACPClient._context_sizes["claude-opus-5-5"] = 250_000
        self.assertEqual(self.profile.get_model_context_length("claude-opus-5-5-low"), 250_000)

        self.profile.invalidate_catalog_cache()
        self.assertIsNone(self.AntigravityACPClient.get_cached_session_info())
        self.assertEqual(self.profile.get_model_context_length("claude-opus-5-5"), 200_000)

    def test_normalize_and_prefixed_profile_helpers(self):
        self.assertEqual(self.profile.normalize_model_id("antigravity-acp/gemini-4-hydrogen"), "gemini-4-hydrogen")
        self.assertEqual(self.profile.normalize_model_id("agy:neon"), "gemini-4-neon")
        self.assertIsNone(self.profile.normalize_model_id(""))
        self.assertEqual(
            self.profile.supported_reasoning_efforts("antigravity-acp/gemini-4-hydrogen"),
            ("low", "medium", "high", "xhigh"),
        )
        self.assertEqual(self.profile.get_model_context_length("antigravity-acp/claude-opus-5-5"), 200_000)


if __name__ == "__main__":
    unittest.main()
