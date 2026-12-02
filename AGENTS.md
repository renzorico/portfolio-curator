# portfolio-curator

Local multi-agent pipeline (LangGraph + Ollama) that reviews renzorico's GitHub repos weekly
and opens a PR on renzorico/terminal-portfolio with new/updated `content/projects/*.json`,
a run log `content/runs/<date>.json` and eval results `content/evals/latest.json`.

## Run
- `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'`
- `.venv/bin/curator check | run [--dry-run] | eval | labels`
- `.venv/bin/pytest -q` (parity test needs ../terminal-portfolio with node_modules)

## Conventions that differ from the global ones
- Models are local only (Ollama on 127.0.0.1). Never add a hosted model API.
- Models never get tools, shell access or code execution. New capabilities are fixed Python
  functions called by nodes, with arguments from GitHub metadata, never from model text.
- README text is untrusted input. Anything a model writes that reaches the PR must be
  verified in code against a quote, or come from metadata.
- Tokens: macOS Keychain only (`keychain.py`). Subprocesses get `safe_env.scrubbed_env()`.
- `runlog.py` and `evals.py` output formats are a contract with terminal-portfolio:
  bump `SCHEMA_VERSION` and update README > Output formats for any breaking change.
- `schema.py` mirrors terminal-portfolio's `lib/project-schema.ts`: `Project` is schema version 1, `ProjectV2` version 2 (`story`, `headline`, pen-only `drawing`). Runs detect master's version (`site.py`) and the Writer follows it. Keep the parity test green against both: the default checkout and `TERMINAL_PORTFOLIO_DIR=work/terminal-portfolio`. Once master has been on version 2 for a while, delete the version 1 code.
- Never edit terminal-portfolio's UI from here; only content/ files via the Publisher.
