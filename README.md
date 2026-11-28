# Antigravity ACP Provider Plugin for Hermes Agent

Connects Hermes Agent to your Google Antigravity subscription and models through the official `agy acp --stdio` server.

## Prerequisites

- Google Antigravity CLI (`agy`) installed and available on `PATH` (or configured via `HERMES_ANTIGRAVITY_ACP_COMMAND` / `AGY_CLI_PATH`).
- Signed in with Google:
  ```bash
  agy acp --login
  ```

## Installation

### Option 1: Install via Hermes CLI (Recommended)

```bash
hermes plugins install Zyo20/hermes-antigravity-acp --enable
```

Later updates:

```bash
hermes plugins update
```

### Option 2: Manual copy

Copy the plugin runtime files into your Hermes user plugins directory:

```bash
mkdir -p ~/.hermes/plugins/model-providers/antigravity-acp
cp __init__.py catalog.py client.py profile.py quota.py warm.py plugin.yaml README.md \
  ~/.hermes/plugins/model-providers/antigravity-acp/
```

Verify the plugin passes Hermes admission validation:

```bash
hermes plugins validate ~/.hermes/plugins/model-providers/antigravity-acp
```

## Usage

Select Antigravity interactively in Hermes:

```bash
hermes model
```

Or run directly with a model and provider (aliases: `antigravity`, `agy`, `agy-acp`):

```bash
hermes -m gemini-4-neon --provider antigravity-acp
```

In chat:

- Use `/reasoning` to adjust `thought_level` (`low`, `medium`, `high`, `xhigh` depending on the selected model).
- Use `/usage` to view your Antigravity subscription tier and process-local session token usage (`input`, `output`, `cached`, `thought`).

## How Hermes context reaches `agy`

`agy acp` 1.5.x answers some instruction-style text sent via `_meta.antigravity.systemPrompt.append`
with a bogus `⚠ RESOURCE_EXHAUSTED (code 429)` after ~150 s, on every model, while the same text in the
user prompt works. So by default the plugin puts Hermes's system prompt, memory and tool schemas at the
top of the `session/prompt` text (kept under ~160 KB, below `agy`'s ~192 KB prompt truncation). Only
history that does not fit spills into `systemPrompt.append`, with a warning in the log.

- `HERMES_ANTIGRAVITY_ACP_SYSTEM_PROMPT_MODE=append` restores the old routing (everything via `systemPrompt.append`).
- If the system context alone exceeds ~120 KB it also goes via `systemPrompt.append`; lower Hermes's
  `memory_char_limit` to avoid that.

## Warm session reuse

After a reply, the plugin keeps that `agy acp` process and ACP session alive in a small idle pool instead of
killing it. When the next Hermes request is exactly the history that session already holds, followed by `agy`'s own
reply and only new tool results / user messages, just those new messages are sent to the parked session
(`New messages since your last reply: ...`). That skips process start-up and `session/new`, and lets the backend
serve the earlier context from cache (`cachedReadTokens`).

Two things work together here. The plugin keeps the `agy` conversation open, so only the new message is sent.
Google's prompt caching then recognises the unchanged earlier part of that conversation and reuses its work
instead of processing it again.

Measured on a live Hermes gateway (Discord, `gemini-4-hydrogen`, `agy` 1.5.19, ~70 KB Hermes system prompt):

| | Cold call (1st message) | Warm hit (2nd message) |
| --- | --- | --- |
| Latency | 7.1 s | 4.4 s |
| Prompt sent to `agy` | 70,588 B | 141 B |
| ACP requests | `initialize`, `session/new`, 2× `set_config_option`, `session/prompt` | `session/prompt` only |
| Uncached input tokens | 27,913 | 2,420 |
| Cached input tokens | 0 | 25,856 (~91% of input) |

That is about 11× fewer uncached input tokens per turn, so warm turns are faster and use far less quota.

Anything else takes the normal cold path with the full history: edited or compressed history, a retried request,
a reply produced by a fallback model, or a different model / reasoning effort / tool list / cwd. The trace line's
`warm=` field shows `hit(turn=N)` or the miss reason (`miss:none-idle`, `miss:other-config(idle=N)`, `miss:reply-differs`, or `miss:history-changed@N/M[...]` with the field, lengths, offset and a short snippet of what changed).

- `HERMES_ANTIGRAVITY_ACP_WARM_SESSIONS` (default `2`): idle sessions kept, least recently used evicted first; `0` disables reuse.
- `HERMES_ANTIGRAVITY_ACP_WARM_TTL_SECONDS` (default `900`): idle sessions older than this are closed.

Each parked session is one idle `agy` process, so budget its memory on small VPSes.

## Quota / `429 RESOURCE_EXHAUSTED` handling

`agy acp` forwards Google quota failures as JSON-RPC errors. The plugin parses the `google.rpc` details
(`ErrorInfo.reason`, quota metric/id, `RetryInfo.retryDelay`, `quotaResetDelay` / `quotaResetTimeStamp`)
and appends them to the error text, e.g.:

```
Antigravity ACP session/prompt failed: ... [code=-32603 | status=RESOURCE_EXHAUSTED; reason=QUOTA_EXHAUSTED; retry in 2h; resets 2026-11-28T14:00:00Z; kind=hard | data={...}]
```

Classification for Hermes's retry/fallback loop:

| Kind | Trigger | Hermes verdict |
| --- | --- | --- |
| `hard` | `QUOTA_EXHAUSTED`, a per-day quota, "quota will reset after ...", or a declared wait > 120 s | `billing`: no retries, fall back now, primary cooled down until `reset_at` |
| `capacity` | `MODEL_CAPACITY_EXHAUSTED` / "no capacity available" | `overloaded`: back off, then fall back |
| `rate` | short `RATE_LIMIT_EXCEEDED` / bare 429 | `rate_limit`: back off (honours `retry_after`), then fall back |

`agy acp` sometimes retries a 429 internally (~140 s) and then returns it as ordinary reply text
(`⚠ RESOURCE_EXHAUSTED (code 429): ...`, `stopReason: end_turn`, no usage). The plugin turns such a
reply into a real error. A 429 that `agy` already retried counts as `hard`, so Hermes falls back
instead of repeating the wait.

Configure `fallback_providers` in Hermes so a hard quota has somewhere to go.

## Environment Overrides

- `HERMES_ANTIGRAVITY_ACP_COMMAND` / `AGY_CLI_PATH`: override the `agy` executable path.
- `HERMES_ANTIGRAVITY_ACP_ARGS`: override ACP launch arguments (default: `acp --stdio`).

## Security Notes

- Runs `agy acp --stdio` as a local subprocess without shell interpolation.
- Never auto-approves `session/request_permission` requests (returns `cancelled`).
- Delegates file read/write requests through Hermes's `cwd`-scoped ACP file safety bridge, and disables file requests during model/session probing.
- Stores no credentials inside the plugin; authentication is owned by the `agy` CLI.
