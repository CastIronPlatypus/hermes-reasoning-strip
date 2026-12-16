"""Tests for the reasoning-strip middleware. Runs without Hermes installed (fake ctx)."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("reasoning_strip", ROOT / "__init__.py")
rs = importlib.util.module_from_spec(spec)
sys.modules["reasoning_strip"] = rs
spec.loader.exec_module(rs)


class FakeCtx:
    def __init__(self, **settings):
        self.settings = settings

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def set_config(self, key, value):
        self.settings[key] = value


def make_ctx(**settings):
    ctx = FakeCtx(**settings)
    rs._ctx = ctx
    return ctx


def apply(request, **settings):
    make_ctx(**settings)
    return rs.strip_reasoning(request=request)


# ------------------------------------------------------------------ fixtures

def two_turn_chat():
    """[user1, assistant1(reasoning+text), user2, assistant2(reasoning+text), user3]"""
    return {
        "model": "test",
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "think1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "reasoning": "think2", "reasoning_details": [{"type": "x"}]},
            {"role": "user", "content": "q3"},
        ],
    }


# ------------------------------------------------------------------ chat-completions

def test_strips_reasoning_from_completed_turns():
    out = apply(two_turn_chat())
    assert out is not None
    msgs = out["request"]["messages"]
    assert all("reasoning_content" not in m and "reasoning" not in m and "reasoning_details" not in m for m in msgs)
    # Content and roles untouched
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"] == "a1" and msgs[3]["content"] == "a2"
    assert out["source"] == "reasoning-strip"
    # Original payload not mutated
    assert "reasoning_content" in two_turn_chat()["messages"][1]


def test_keeps_reasoning_of_inflight_turn():
    req = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "think1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}], "reasoning_content": "think2"},
            {"role": "tool", "tool_call_id": "c1", "content": "result"},
        ],
    }
    out = apply(req)
    msgs = out["request"]["messages"]
    assert "reasoning_content" not in msgs[1]  # completed turn stripped
    assert msgs[3].get("reasoning_content") == "think2"  # in-flight tool loop kept
    assert msgs[3]["tool_calls"] == [{"id": "c1"}]


def test_tool_result_user_message_does_not_reset_boundary():
    # Anthropic delivers tool results as user messages; the whole loop is still one turn.
    req = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "q1"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a1"}, {"type": "tool_use", "id": "c1"}], "reasoning_content": "t1"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "final"}], "reasoning_content": "t2"},
        ],
    }
    assert apply(req) is None  # no completed turn yet -> nothing to strip


def test_strip_current_turn_option():
    req = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "t1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2", "reasoning_content": "t2"},
        ],
    }
    out = apply(req, strip_current_turn=True)
    msgs = out["request"]["messages"]
    assert all("reasoning_content" not in m for m in msgs)


def test_anthropic_thinking_blocks_stripped_from_past_turns():
    req = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "q1"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                    {"type": "text", "text": "a1"},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "q2"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "x"},
                    {"type": "tool_use", "id": "c1"},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "q3"}]},
        ],
    }
    out = apply(req)
    msgs = out["request"]["messages"]
    assert msgs[1]["content"] == [{"type": "text", "text": "a1"}]
    assert msgs[3]["content"] == [{"type": "tool_use", "id": "c1"}]


def test_thinking_only_message_left_untouched():
    # Stripping must never create an empty assistant message.
    req = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"}]},
            {"role": "user", "content": "q2"},
        ],
    }
    assert apply(req) is None


def test_compaction_checkpoint_never_stripped():
    req = {
        "messages": [
            {"role": "user", "content": "q1"},
            {
                "role": "assistant",
                "content": "summary",
                "codex_reasoning_items": [{"type": "compaction", "encrypted_content": "state"}],
            },
            {"role": "user", "content": "q2"},
        ],
    }
    assert apply(req) is None


def test_custom_strip_keys():
    req = {
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "keep-me", "reasoning": "strip-me"},
            {"role": "user", "content": "q2"},
        ],
    }
    out = apply(req, strip_keys=["reasoning"])
    msgs = out["request"]["messages"]
    assert msgs[1].get("reasoning_content") == "keep-me"
    assert "reasoning" not in msgs[1]


def test_top_level_reasoning_config_untouched():
    req = two_turn_chat()
    req["reasoning"] = {"effort": "high"}
    out = apply(req)
    assert out["request"]["reasoning"] == {"effort": "high"}


# ------------------------------------------------------------------ Responses / Codex input

def test_input_payload_reasoning_items_dropped():
    req = {
        "model": "gpt-5",
        "input": [
            {"type": "message", "role": "user", "content": "q1"},
            {"type": "reasoning", "id": "r1", "encrypted_content": "cipher"},
            {"type": "message", "role": "assistant", "content": "a1"},
            {"type": "message", "role": "user", "content": "q2"},
            {"type": "reasoning", "id": "r2", "encrypted_content": "cipher2"},
            {"type": "message", "role": "assistant", "content": "a2"},
        ],
    }
    out = apply(req)
    items = out["request"]["input"]
    types = [(i.get("type"), i.get("role"), i.get("id")) for i in items]
    # r1 sat in a completed turn and is gone; r2 follows the last user message (in-flight) and stays.
    assert ("reasoning", None, "r1") not in types
    assert ("reasoning", None, "r2") in types
    assert types == [
        ("message", "user", None),
        ("message", "assistant", None),
        ("message", "user", None),
        ("reasoning", None, "r2"),
        ("message", "assistant", None),
    ]


def test_input_payload_inflight_reasoning_kept():
    req = {
        "input": [
            {"type": "message", "role": "user", "content": "q1"},
            {"type": "reasoning", "id": "r1", "encrypted_content": "c1"},
            {"type": "message", "role": "assistant", "content": "a1"},
            {"type": "message", "role": "user", "content": "q2"},
            {"type": "reasoning", "id": "r2", "encrypted_content": "c2"},
            {"type": "message", "role": "assistant", "content": None, "tool_calls": [{"id": "c"}]},
        ],
    }
    out = apply(req)
    items = out["request"]["input"]
    assert items[-2] == {"type": "reasoning", "id": "r2", "encrypted_content": "c2"}


def test_input_compaction_item_kept():
    req = {
        "input": [
            {"type": "message", "role": "user", "content": "q1"},
            {"type": "compaction", "encrypted_content": "state"},
            {"type": "message", "role": "user", "content": "q2"},
        ],
    }
    assert apply(req) is None


# ------------------------------------------------------------------ no-ops, kill switches, robustness

def test_noop_when_no_reasoning():
    assert apply({"messages": [{"role": "user", "content": "q"}]}) is None


def test_noop_when_no_user_message():
    req = {"messages": [{"role": "assistant", "content": "a", "reasoning_content": "t"}]}
    assert apply(req) is None


def test_kill_switch_env(monkeypatch):
    monkeypatch.setenv("REASONING_STRIP_DISABLE", "1")
    assert apply(two_turn_chat()) is None


def test_kill_switch_off_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "reasoning-strip.off").write_text("")
    assert apply(two_turn_chat()) is None
    monkeypatch.delenv("REASONING_STRIP_DISABLE", raising=False)
    (tmp_path / "reasoning-strip.off").unlink()
    assert apply(two_turn_chat()) is not None


def test_malformed_payloads_fail_open():
    for bad in [None, "string", {}, {"messages": "junk"}, {"messages": [None, 3]}, {"input": "junk"}, {"input": [None]}]:
        assert apply(bad) is None


def test_non_dict_messages_items_skipped():
    req = {"messages": [{"role": "user", "content": "q1"}, "junk", {"role": "assistant", "content": "a", "reasoning_content": "t"}, {"role": "user", "content": "q2"}]}
    out = apply(req)
    msgs = out["request"]["messages"]
    assert msgs[1] == "junk"
    assert "reasoning_content" not in msgs[2]


# ------------------------------------------------------------------ savings accounting

class RecordingCtx(FakeCtx):
    def __init__(self, **settings):
        super().__init__(**settings)
        self.commands = {}
        self.middleware = []

    def register_command(self, name, handler, description=""):
        self.commands[name] = handler

    def register_middleware(self, kind, callback):
        self.middleware.append((kind, callback))


@pytest.fixture
def clean_savings():
    rs._saved_tokens.clear()
    yield rs._saved_tokens
    rs._saved_tokens.clear()


def test_register_wires_middleware_and_command(clean_savings):
    ctx = RecordingCtx()
    rs._ctx = ctx
    rs.register(ctx)
    assert ("llm_request", rs.strip_reasoning) in ctx.middleware
    assert "reasoning-saved" in ctx.commands


def test_savings_accumulate_per_session(clean_savings):
    make_ctx()
    req = two_turn_chat()
    rs.strip_reasoning(request=req, session_id="sess-a")
    rs.strip_reasoning(request=req, session_id="sess-a")
    rs.strip_reasoning(request=req, session_id="sess-b")
    assert "sess-a" in clean_savings and "sess-b" in clean_savings
    cum_a, last_a = clean_savings["sess-a"]
    assert cum_a > last_a > 0  # two strips: cumulative grows, "last" is one strip's worth
    assert clean_savings["sess-b"][0] == last_a  # same payload, same per-strip savings


def test_no_savings_recorded_without_strip(clean_savings):
    make_ctx()
    assert rs.strip_reasoning(request={"messages": [{"role": "user", "content": "q"}]}, session_id="s") is None
    assert clean_savings == {}


def test_savings_ignored_without_session_id(clean_savings):
    make_ctx()
    rs.strip_reasoning(request=two_turn_chat())
    assert clean_savings == {}


def test_command_reports_saved(clean_savings):
    make_ctx()
    rs.strip_reasoning(request=two_turn_chat(), session_id="local-abcdef123456")
    out = rs._reasoning_saved_command("")
    assert "tokens smaller RIGHT NOW" in out
    assert "abcdef123456" in out
    assert "cumulative" in out


def test_command_empty(clean_savings):
    make_ctx()
    out = rs._reasoning_saved_command("")
    assert "no reasoning stripped yet" in out


def test_command_off_when_killed(monkeypatch, clean_savings):
    monkeypatch.setenv("REASONING_STRIP_DISABLE", "1")
    make_ctx()
    rs._saved_tokens["s"] = (100, 50)
    assert "OFF" in rs._reasoning_saved_command("")
