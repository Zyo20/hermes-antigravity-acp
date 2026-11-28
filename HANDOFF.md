# Handoff: `hermes-antigravity-acp` (after the 429 fix and warm sessions)

## Repo & install paths
- **GitHub:** `https://github.com/Zyo20/hermes-antigravity-acp`, branch `main`, commit `bed1e84`, plugin `v1.1.2`.
  Push straight to `main`; don't open PRs. `hermes plugins update` pulls from `main`.
- **Local repo:** `/home/intern01/.gemini/antigravity/scratch/hermes-antigravity-acp`
- **Local Hermes plugin:** `/home/intern01/.hermes/plugins/model-providers/antigravity-acp`
- **VPS (`ssh <VPS_HOST>`, `sudo -u <VPS_USER> -i`):** plugin in `<VPS_HOME>/.hermes/plugins/antigravity-acp`, config in
  `<VPS_HOME>/.hermes/config.yaml`, logs in `<VPS_HOME>/.hermes/logs/{agent,errors,gateway}.log`.
  `agy` 1.5.19 is at `<VPS_HOME>/.local/bin/agy`.

Placeholders: `<VPS_HOST>` = SSH alias of the VPS, `<VPS_USER>` = account running the Hermes gateway,
`<VPS_HOME>` = that account's home directory.

## Files
| File | Purpose |
| --- | --- |
| `__init__.py`, `plugin.yaml` | Plugin entry and manifest (`kind: model-provider`, zero dependencies) |
| `catalog.py` | Model catalog, aliases, `strip_provider_prefix`, model/effort splitting |
| `client.py` | `AntigravityACPClient` (subclass of Hermes `agent.acp_client.ACPClient`): prompt building, cold and warm paths, error-as-reply detection, per-call trace |
| `profile.py` | `AntigravityACPProfile` (Hermes `ProviderProfile`), `_classify_antigravity_error` |
| `quota.py` | Parses Google `google.rpc` 429 details and classifies them as `hard`, `capacity` or `rate` |
| `warm.py` | `ACPConnection`, `WarmPool`, and history matching (`message_payload`, `reply_signature`, `match_delta_start`) |
| `tests/test_antigravity_acp.py` | 44 unit and fake-ACP protocol tests |

**Do not re-add `pyproject.toml`.** The Hermes plugin manager runs `uv sync` and an editable build on it, which fails on this flat layout (`ce7a77c`).

## What was wrong (root cause, confirmed on the VPS)
The "persistent 429 RESOURCE_EXHAUSTED" was **not a quota problem**. `agy acp` 1.5.19 rejects some
instruction-style text sent through `session/new` `_meta.antigravity.systemPrompt.append`. It retries
internally for about 150 s, then returns `⚠ RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).`
as a normal assistant message, with `stopReason: end_turn` and no usage.

Evidence from tests run with `agy` directly, bypassing Hermes:
- `agy -p` and small ACP probes worked instantly. 70 KB of memory text and two parallel sessions also worked.
- Replaying Hermes's real 68.6 KB system prompt from a normal shell failed the same way, so it is not caused by the gateway environment.
- A bisect narrowed it to Hermes guidance paragraphs (for example the "# Finishing the job" block). Each
  paragraph alone fails, and removing that block wasn't enough, so it isn't one magic phrase.
- The same paragraph failed on `gemini-4-hydrogen`, `gemini-3.8-flash` and `claude-sonnet-5-5` (so it's `agy`, not the model),
  worked in 3.7 s when placed in the user prompt instead, and neutral prose in `systemPrompt.append` worked.

Also ruled out: an API key leaking in through `~/.hermes/.env` (there were no Google variables), and
`HOME`. The trace once showed `HOME=None`, but that was a race in the trace code itself (fixed in v1.0.7).
`MEMORY.md` is only about 14.5 KB now, not the 196 KB mentioned in the previous handoff.

## What changed (v1.0.3 → v1.1.2)
- **v1.0.3:** `AntigravityACPError` carries the JSON-RPC `code`/`data`, `status_code=429` and a body with
  `retry_after`. `_request_error` appends a quota summary. The profile classifies a hard quota (`QUOTA_EXHAUSTED`,
  per-day, or a wait over 120 s) as `billing`: no retry, fall back immediately, cooldown until `reset_at`. Capacity errors
  map to `overloaded`; short throttles map to `rate_limit`.
- **v1.0.4 / v1.0.6:** one trace line per call, logged as a warning to `errors.log` when the call is slow (≥60 s),
  errored, empty, or had permissions denied; otherwise INFO in `agent.log`. It includes rpc timings, update kinds,
  `agy`'s own tool use, denied permissions, the child's pid, `HOME` and binary, and the *names* of auth env vars.
  `HERMES_ANTIGRAVITY_ACP_DUMP_DIR` saves a failing request for replay (opt-in).
- **v1.0.5:** `agy`'s error-as-reply (`<STATUS> (code NNN): …` with no usage) is raised as a real error.
  A 429 that `agy` already retried is tagged `AGY_RETRIES_EXHAUSTED` and treated as `hard`.
- **v1.0.7 (the actual fix):** default `HERMES_ANTIGRAVITY_ACP_SYSTEM_PROMPT_MODE=prompt`. System prompt, memory and tools go
  at the top of the `session/prompt` text, under 160 KB. Only history that doesn't fit spills to `systemPrompt.append`
  (logged as a warning); a system context over ~120 KB also falls back to append. Setting `append` restores the old routing.
- **v1.1.0–v1.1.2:** warm session reuse (below), clearer miss reasons, README results.

## Warm session reuse (v1.1.x)
After a successful reply, the plugin parks the `agy` process and its ACP session in a process-wide pool (`warm.POOL`).
On the next call, the incoming messages must be **exactly** the parked session's history, then `agy`'s own reply,
then only new non-assistant messages. If so, only those new messages are sent (`New messages since your last reply: …`).
Anything else takes the unchanged cold path.

- Warm key: command, args, cwd, model, reasoning effort, tools, tool_choice, prompt mode.
- `HERMES_ANTIGRAVITY_ACP_WARM_SESSIONS` (default 2; 0 disables) and `HERMES_ANTIGRAVITY_ACP_WARM_TTL_SECONDS` (default 900).
- Leased connections are killed by `close()`/`cancel()`. Parked sessions survive Hermes closing its per-request clients.
  Errors and error-as-reply discard the session. A reaper thread and an `atexit` hook clean up.
- The trace's `warm=` field shows `hit(turn=N)`, `miss:none-idle`, `miss:other-config(idle=N)`, `miss:reply-differs`,
  `miss:foreign-assistant`, `miss:no-new-messages`, `miss:delta-too-large`, `miss:process-exited`, or
  `miss:history-changed@N/M[role=… fields=… len=a->b at=offset old='…' new='…']`.

Measured on the VPS (Discord, hydrogen): cold 7.1 s, 70,588 B prompt, 27,913 uncached + 0 cached tokens.
Warm hit 4.4 s, 141 B prompt, only `session/prompt`, 2,420 uncached + 25,856 cached tokens.

## Current status
- Fixed and verified live: replies take about 6–7 s cold and about 4–5 s warm, with real usage numbers.
- **Open:** one `history-changed@7` miss happened right after the v1.0.x → v1.1.0 transition (before the miss detail
  existed). It isn't known whether Hermes rewrites earlier rows mid-conversation; check the `warm=` field over a longer chat.
- **Open:** requests that overflow 160 KB, or a system context over ~120 KB, still use `systemPrompt.append` and can hit the
  `agy` bug. The v1.0.5 error path then makes Hermes fall back, so keep `fallback_providers` set and `memory_char_limit` sane.
- **Open:** report the `agy` bug upstream, using the paragraph that fails via `systemPrompt.append` but works in the prompt.
- **VPS cleanup**, if not done yet: remove the `HERMES_ANTIGRAVITY_ACP_DUMP_DIR` line from `~/.hermes/.env`, delete
  `~/.hermes/agy-debug` (a copy of the system prompt) and `/tmp/agy-bisect-*`, then restart the gateway.
  The debug scripts `~/acp_probe.py`, `~/agy_bisect.py` and `~/agy_matrix.py` on the VPS are fine to keep.

## Useful commands
Local tests and validation:
```bash
PYTHONPATH=/home/intern01/.hermes/hermes-agent \
  /home/intern01/.hermes/tools/python-3.14.9+20261021-linux-x64/bin/python3 \
  -m unittest discover -s /home/intern01/.gemini/antigravity/scratch/hermes-antigravity-acp/tests -v
```
```bash
hermes plugins validate /home/intern01/.gemini/antigravity/scratch/hermes-antigravity-acp
```

Deploy on the VPS:
```bash
hermes plugins update antigravity-acp
```
```bash
hermes gateway restart
```

Inspect recent calls on the VPS:
```bash
grep "Antigravity ACP call:" <VPS_HOME>/.hermes/logs/agent.log | tail -3 | grep -oE "warm=.*\] |warm=[^ ]+|elapsed=[^ ]+|prompt=[^ ]+|usage\([^)]*\)"
```
```bash
grep "Antigravity ACP call:" <VPS_HOME>/.hermes/logs/errors.log | tail -5
```

Probe `agy` directly, bypassing Hermes (prints every ACP message with timings; the optional 2nd argument is a file sent as `systemPrompt.append`):
```bash
python3 ~/acp_probe.py gemini-4-hydrogen [path/to/system_append.txt]
```
