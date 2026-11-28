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
cp __init__.py catalog.py client.py profile.py plugin.yaml README.md \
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

## Environment Overrides

- `HERMES_ANTIGRAVITY_ACP_COMMAND` / `AGY_CLI_PATH`: override the `agy` executable path.
- `HERMES_ANTIGRAVITY_ACP_ARGS`: override ACP launch arguments (default: `acp --stdio`).

## Security Notes

- Runs `agy acp --stdio` as a local subprocess without shell interpolation.
- Never auto-approves `session/request_permission` requests (returns `cancelled`).
- Delegates file read/write requests through Hermes's `cwd`-scoped ACP file safety bridge, and disables file requests during model/session probing.
- Stores no credentials inside the plugin; authentication is owned by the `agy` CLI.
