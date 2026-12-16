"""reasoning-strip: keep reasoning visible in chat, but out of the replayed context.

Hermes replays stored assistant reasoning to every provider that can read it
(``reasoning_content`` / ``reasoning`` / ``reasoning_details`` on chat-completions routes,
Anthropic ``thinking`` content blocks, Codex/Responses ``reasoning`` input items). With a
high reasoning setting that replay bloats every subsequent request and burns the context
window — even though the reasoning made the model's *actions* shorter, not longer.

This plugin registers an ``llm_request`` middleware that strips the reasoning carriers of
COMPLETED turns from the outgoing request payload, provider-agnostically:

* chat-completions / Anthropic ``messages`` payloads: top-level reasoning keys plus
  ``thinking`` / ``redacted_thinking`` content blocks of past assistant messages.
* Responses / Codex ``input`` payloads: ``reasoning`` items before the current turn.

The turn boundary is the last real user/developer message (an Anthropic ``user`` message
carrying ``tool_result`` blocks does NOT reset it — a tool loop is still the current turn).
Everything from that message on is the in-flight turn and is left untouched by default, so
providers that require a reasoning echo mid-tool-loop keep working. Set
``strip_current_turn: true`` to strip everything instead.

Reasoning still streams to the chat UI — only the bytes sent back to the provider are
removed. The context meter reads provider-reported ``usage.prompt_tokens``, so it stops
counting stripped reasoning on its own.

What is never touched: the current turn (default), compaction checkpoints (a
``codex_reasoning_items`` entry with ``type == "compaction"``, or a ``compaction`` input
item — cumulative state that stands in for pruned history), the request's own top-level
``reasoning`` effort config, and message role structure (messages are never removed from a
``messages`` payload, so role alternation cannot break).

Settings live under ``plugins.entries.reasoning-strip.settings`` (see plugin.yaml
``config_schema``; edit in the Desktop Plugins hub or ``hermes plugins config
reasoning-strip``). Kill switches: ``REASONING_STRIP_DISABLE=1`` or the file
``$HERMES_HOME/reasoning-strip.off``. Fails open: any error sends the request unmodified.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

logger = logging.getLogger("hermes.plugins.reasoning-strip")

# Top-level assistant message keys that carry replayed reasoning on chat-completions routes.
DEFAULT_STRIP_KEYS: tuple[str, ...] = (
    "reasoning_content",
    "reasoning",
    "reasoning_details",
    "codex_reasoning_items",
)
# Anthropic content block types that carry thinking.
THINKING_BLOCK_TYPES: frozenset[str] = frozenset({"thinking", "redacted_thinking"})
# Roles that start a new turn. An Anthropic user message carrying tool_result blocks is a
# tool loop continuation, not a turn start, and does not move the boundary.
TURN_START_ROLES: frozenset[str] = frozenset({"user", "developer"})
# Responses/Codex input item type that carries encrypted reasoning. ``compaction`` items are
# cumulative checkpoints and are deliberately NOT in this set.
REASONING_ITEM_TYPES: frozenset[str] = frozenset({"reasoning"})

_ctx: Any = None  # PluginContext, set in register()

# Per-session savings estimates keyed by session_id: (cumulative wire tokens saved,
# tokens saved by the most recent strip = what the context would carry without the plugin).
# Filled by the middleware (which sees both the original and stripped payloads) and read by
# the /reasoning-saved command. Best-effort estimates, reset on process restart — a display
# aid, not a billing figure.
_saved_tokens: dict[str, tuple[int, int]] = {}
_saved_lock = threading.Lock()


# --------------------------------------------------------------------------- settings

def _enabled() -> bool:
    """Kill switches: env var or an ``.off`` file in the profile home."""
    if os.environ.get("REASONING_STRIP_DISABLE"):
        return False
    home = os.environ.get("HERMES_HOME") or os.path.join(os.path.expanduser("~"), ".hermes")
    if os.path.exists(os.path.join(home, "reasoning-strip.off")):
        return False
    return True


def _settings() -> dict[str, Any]:
    settings: dict[str, Any] = {
        "strip_current_turn": False,
        "strip_keys": list(DEFAULT_STRIP_KEYS),
    }
    if _ctx is None:
        return settings
    try:
        settings["strip_current_turn"] = bool(_ctx.get_config("strip_current_turn", False))
        keys = _ctx.get_config("strip_keys", None)
        if isinstance(keys, list) and keys and all(isinstance(k, str) and k for k in keys):
            settings["strip_keys"] = list(keys)
    except Exception:  # pragma: no cover - a broken settings read must not disable the plugin
        logger.debug("reasoning-strip: settings read failed; using defaults", exc_info=True)
    return settings


# --------------------------------------------------------------------------- helpers

def _is_compaction_carrier(msg: dict[str, Any]) -> bool:
    """True when an assistant message carries a compaction checkpoint. Checkpoints stand in
    for pruned history and must survive every strip."""
    items = msg.get("codex_reasoning_items")
    if isinstance(items, list):
        return any(isinstance(item, dict) and item.get("type") == "compaction" for item in items)
    return False


def _is_tool_result_user(msg: dict[str, Any]) -> bool:
    """Anthropic delivers tool results as ``user`` messages; they continue the current turn
    instead of starting a new one."""
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, list):
        return any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    return False


def _turn_boundary(messages: list[Any]) -> int:
    """Index of the last real turn-start message. Everything before it is a completed turn."""
    boundary = 0
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") in TURN_START_ROLES and not _is_tool_result_user(msg):
            boundary = i
    return boundary


def _input_item_boundary(items: list[Any]) -> int:
    """Same boundary for Responses/Codex ``input`` item lists."""
    boundary = 0
    for i, item in enumerate(items):
        if (
            isinstance(item, dict)
            and item.get("type") in (None, "message")
            and item.get("role") in TURN_START_ROLES
        ):
            boundary = i
    return boundary


def _strip_assistant(msg: dict[str, Any], strip_keys: tuple[str, ...]) -> tuple[dict[str, Any], bool]:
    """Strip reasoning carriers from one assistant message.

    Returns ``(message, changed)``. The message object is only ever replaced, never mutated,
    and a message is returned untouched when stripping would empty it (an assistant message
    whose only payload was reasoning — the core drops those from the wire copy anyway, but
    an empty assistant turn must never be created here).
    """
    out: Optional[dict[str, Any]] = None
    changed = False
    for key in strip_keys:
        if key in msg:
            if out is None:
                out = dict(msg)
            del out[key]
            changed = True
    content = (out if out is not None else msg).get("content")
    if isinstance(content, list):
        kept = [
            block for block in content
            if not (isinstance(block, dict) and block.get("type") in THINKING_BLOCK_TYPES)
        ]
        if len(kept) != len(content) and kept:
            if out is None:
                out = dict(msg)
            out["content"] = kept
            changed = True
    return (out if out is not None else msg), changed


# --------------------------------------------------------------------------- payload strips

def _strip_messages_payload(request: dict[str, Any], strip_keys: tuple[str, ...], strip_current: bool) -> Optional[dict[str, Any]]:
    """chat-completions / Anthropic: strip completed-turn assistant reasoning from ``messages``."""
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    boundary = len(messages) if strip_current else _turn_boundary(messages)
    new_messages: list[Any] = []
    new_request: Optional[dict[str, Any]] = None
    stripped = 0
    for i, msg in enumerate(messages):
        if (
            i < boundary
            and isinstance(msg, dict)
            and msg.get("role") == "assistant"
            and not _is_compaction_carrier(msg)
        ):
            out, changed = _strip_assistant(msg, strip_keys)
            if changed:
                stripped += 1
                if new_request is None:
                    new_request = dict(request)
                new_messages.append(out)
                continue
        new_messages.append(msg)
    if not stripped or new_request is None:
        return None
    new_request["messages"] = new_messages
    logger.debug("reasoning-strip: stripped reasoning from %d past assistant message(s)", stripped)
    return new_request


def _strip_input_payload(request: dict[str, Any], strip_keys: tuple[str, ...], strip_current: bool) -> Optional[dict[str, Any]]:
    """Responses/Codex: drop ``reasoning`` items and strip assistant message keys from ``input``."""
    items = request.get("input")
    if not isinstance(items, list) or not items:
        return None
    boundary = len(items) if strip_current else _input_item_boundary(items)
    new_items: list[Any] = []
    new_request: Optional[dict[str, Any]] = None
    stripped = 0
    for i, item in enumerate(items):
        if i < boundary and isinstance(item, dict):
            itype = item.get("type")
            if itype in REASONING_ITEM_TYPES:
                stripped += 1
                if new_request is None:
                    new_request = dict(request)
                continue  # drop the reasoning item entirely
            if itype in (None, "message") and item.get("role") == "assistant" and not _is_compaction_carrier(item):
                out, changed = _strip_assistant(item, strip_keys)
                if changed:
                    stripped += 1
                    if new_request is None:
                        new_request = dict(request)
                    new_items.append(out)
                    continue
        new_items.append(item)
    if not stripped or new_request is None:
        return None
    new_request["input"] = new_items
    logger.debug("reasoning-strip: stripped reasoning from %d past input item(s)", stripped)
    return new_request


def _payload_tokens(request: dict[str, Any]) -> Optional[int]:
    """Rough token size of a payload's message list, for the savings estimate. Uses Hermes'
    own estimator when importable; falls back to chars/4. Returns None when there is no
    messages/input list to measure."""
    messages = request.get("messages") if isinstance(request.get("messages"), list) else request.get("input")
    if not isinstance(messages, list):
        return None
    try:
        from agent.model_metadata import estimate_messages_tokens_rough

        return int(estimate_messages_tokens_rough(messages))
    except Exception:
        total = 0
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str):
                    total += len(content)
                for key in DEFAULT_STRIP_KEYS:
                    value = msg.get(key)
                    if isinstance(value, str):
                        total += len(value)
        return total // 4


def _record_savings(session_id: str, saved: int) -> None:
    if not session_id or saved <= 0:
        return
    with _saved_lock:
        cumulative, _ = _saved_tokens.get(session_id, (0, 0))
        _saved_tokens[session_id] = (cumulative + saved, saved)


def _format_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _reasoning_saved_command(raw_args: str = "") -> Optional[str]:
    """``/reasoning-saved``: report the estimated tokens this plugin has kept out of the wire."""
    if not _enabled():
        return "reasoning-strip is currently OFF (kill switch active) — nothing is being stripped."
    with _saved_lock:
        snapshot = dict(_saved_tokens)
    if not snapshot:
        return ("reasoning-strip: no reasoning stripped yet this process lifetime.\n"
                "Reasoning from completed turns is stripped from every outgoing request; "
                "the figure appears after the first turn that carries prior-turn reasoning.")
    total_cumulative = sum(v[0] for v in snapshot.values())
    total_last = sum(v[1] for v in snapshot.values())
    lines = [
        f"reasoning-strip: context is ~{_format_tokens(total_last)} tokens smaller RIGHT NOW "
        f"(reasoning kept out of the current request payloads)",
        f"cumulative ~{_format_tokens(total_cumulative)} tokens kept off the wire across all requests "
        f"(estimates, this process lifetime):",
    ]
    for sid, (cumulative, last) in sorted(snapshot.items(), key=lambda kv: -kv[1][1])[:10]:
        short = sid.replace("local-", "")[:12]
        lines.append(f"  now {_format_tokens(last):>7} | cumulative {_format_tokens(cumulative):>8}  {short}")
    settings = _settings()
    lines.append(f"mode: strip_current_turn={settings['strip_current_turn']}, keys={', '.join(settings['strip_keys'])}")
    return "\n".join(lines)


def strip_reasoning(request: Any = None, **context: Any) -> Optional[dict[str, Any]]:
    """The ``llm_request`` middleware callback. Returns ``{"request": ...}`` when the payload
    changed, ``None`` otherwise. Never raises: the request goes out unmodified on any error."""
    try:
        if not _enabled() or not isinstance(request, dict):
            return None
        settings = _settings()
        strip_keys = tuple(settings["strip_keys"])
        strip_current = bool(settings["strip_current_turn"])
        new_request = _strip_messages_payload(request, strip_keys, strip_current)
        if new_request is None:
            new_request = _strip_input_payload(request, strip_keys, strip_current)
        if new_request is None:
            return None
        try:
            before = _payload_tokens(request)
            after = _payload_tokens(new_request)
            if before is not None and after is not None and before > after:
                _record_savings(str(context.get("session_id") or ""), before - after)
        except Exception:
            pass  # savings accounting is display-only; never let it affect the request
        return {"request": new_request, "source": "reasoning-strip"}
    except Exception:  # pragma: no cover - fail open, the core also catches, but don't rely on it
        logger.debug("reasoning-strip: middleware failed; request goes out unmodified", exc_info=True)
        return None


# --------------------------------------------------------------------------- registration

def register(ctx: Any) -> None:
    """Hermes plugin entry point."""
    global _ctx
    _ctx = ctx
    ctx.register_middleware("llm_request", strip_reasoning)
    try:
        ctx.register_command(
            "reasoning-saved",
            _reasoning_saved_command,
            description="Show how many context tokens reasoning-strip has kept out of the wire",
        )
    except Exception:
        logger.debug("reasoning-strip: /reasoning-saved command registration failed", exc_info=True)
    logger.debug("reasoning-strip: registered llm_request middleware")
