# hermes-reasoning-strip

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that keeps reasoning
(thinking) tokens **visible in chat but out of the context sent back to the model**.

High reasoning settings make models smarter and their actions shorter — but Hermes replays
every past turn's reasoning to the provider on every subsequent request, so the context
window fills with thinking text you already consumed. This plugin strips that replay.

## What it does

- Reasoning still streams live to the Desktop app / CLI / TUI exactly as before — the
  transcript keeps it, so you can still read what the model thought.
- Before each request leaves, an `llm_request` middleware removes the reasoning carriers of
  **completed turns** from the outgoing payload:
  - chat-completions routes: `reasoning_content`, `reasoning`, `reasoning_details`,
    `codex_reasoning_items` (configurable key list)
  - Anthropic routes: `thinking` / `redacted_thinking` content blocks
  - Responses/Codex routes: `reasoning` input items
- The **in-flight turn keeps its reasoning** (default), so providers that require a reasoning
  echo mid-tool-loop (some DeepSeek/R1 routers) keep working. Set
  `strip_current_turn: true` to strip everything for maximum savings.
- The turn boundary is the last real user/developer message. An Anthropic `user` message
  carrying `tool_result` blocks does **not** reset it — a tool loop is still one turn.
- Compaction checkpoints are never stripped (they stand in for pruned history).
- The status-bar context meter reads provider-reported `usage.prompt_tokens`, so once
  reasoning stops going out, the meter stops counting it — automatically, for every
  provider.

Works with any model or provider: the middleware is payload-shape aware (messages vs input)
and provider-agnostic. Fails open: any internal error sends the request unmodified.

## Install

```bash
hermes plugins install CastIronPlatypus/hermes-reasoning-strip
hermes plugins enable reasoning-strip
```

Then start a new session (or restart the gateway). Per profile: run the install once per
profile you want it in (`HERMES_HOME=<profile-dir> hermes plugins install ...`).

## Slash command: `/reasoning-saved`

Type `/reasoning-saved` in any session (CLI, TUI, Desktop, messaging) to see what the
plugin has saved, per session:

- **now** — how much smaller the current request payloads are (the reasoning kept out of
  the conversation right now)
- **cumulative** — total estimated tokens kept off the wire across all requests since the
  gateway process started

Figures are estimates (this process's lifetime); the middleware measures the original and
stripped payloads on every request and never lets an accounting error affect the request.

## Settings

Desktop: Capabilities → Plugins → Reasoning Strip. Or
`hermes plugins config reasoning-strip`, or directly in `config.yaml`:

```yaml
plugins:
  entries:
    reasoning-strip:
      settings:
        strip_current_turn: false   # also strip the in-flight turn's reasoning
        strip_keys:                 # top-level assistant keys removed from past turns
          - reasoning_content
          - reasoning
          - reasoning_details
          - codex_reasoning_items
```

Kill switches (no uninstall needed): `REASONING_STRIP_DISABLE=1` in the environment, or an
empty file `$HERMES_HOME/reasoning-strip.off`.

## Verify it works

1. Run a two-turn session with a reasoning model (turn 1 should show thinking in the UI).
2. `HERMES_DUMP_REQUESTS=1` and inspect the turn-2 request dump in
   `~/.hermes/sessions/` (or the profile's `sessions/`): the turn-1 assistant message has
   no `reasoning_content`/`reasoning`/`reasoning_details` key, while the transcript still
   shows the thinking.
3. The context meter should read lower than an equivalent session without the plugin.

## Caveats

- The `/context` breakdown grid estimates from stored history and may still count
  reasoning; the status-bar meter (provider usage) does not.
- Providers that *require* replayed reasoning for correctness across turns (beyond the
  in-flight tool loop) are a judgment call per provider — disable the plugin
  (`hermes plugins disable reasoning-strip`) if one misbehaves.
- Auxiliary calls (compression, titling, vision) build their own payloads and are not
  affected by this middleware.

## Development

```bash
uv run --with pytest pytest tests/ -q
```

The middleware is pure Python with no Hermes imports at module level; tests load
`__init__.py` directly with a fake plugin context.

## License

MIT — see [LICENSE](LICENSE).
