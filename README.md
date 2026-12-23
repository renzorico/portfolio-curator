# portfolio-curator

A local multi-agent pipeline that reviews my GitHub repos every week and proposes
portfolio updates as a pull request on [terminal-portfolio](https://github.com/renzorico/terminal-portfolio).
All models run on my Mac through Ollama. Nothing reaches the site until I merge the PR.

## Architecture

```mermaid
flowchart LR
    GH[(GitHub API<br/>via gh)] --> S[Scout<br/><i>no model</i>]
    S --> A[Analyst<br/>qwen3:14b]
    A --> J[Judge<br/>qwen3:14b + rules]
    J --> V[Fact-checker<br/>checks the facts]
    V --> W[Writer<br/>qwen2.5:14b-instruct]
    W --> D[Designer<br/>qwen3:14b + code]
    D --> F[Fact-checker<br/>code + qwen3:14b]
    F -- "rejected draft<br/>(max 2 revisions)" --> W
    F --> P[Publisher<br/><i>no model</i>]
    P --> B[npm run build]
    B --> PR[[PR on terminal-portfolio]]
    E[evals/labels.csv] -. curator eval .-> A
    A & J & W & F -. spans .-> PH[(Phoenix<br/>127.0.0.1:6006)]
```

The graph is a LangGraph `StateGraph` ([`graph.py`](portfolio_curator/graph.py)). Each stage
handles every repo before the next stage starts, so each model stays loaded for a whole stage
instead of being swapped per repo on one GPU.

| Node | Model | What it does |
|---|---|---|
| Scout | none | Lists repos pushed in the last 7 days with `gh`: README, languages, homepage, commit counts, contributors, current portfolio entries. Applies exclusion rules (forks, `data-*` Le Wagon exercises, dotfiles). |
| Analyst | qwen3:14b | Extracts claims and metrics from the README. Each one quotes a README line and gives its line number. |
| Judge | qwen3:14b + rules | Scores five criteria, 0-2 each. The model scores real data, shipped end to end, and DA/DS relevance, and flags course exercises. Code scores "numbers with a source" (metrics whose quote is verified) and recency, and sets shipped to 2 when the repo links an http(s) homepage (the model tended to ignore it). The total gives the tier: featured ≥8, standard ≥6, archive ≥4, otherwise skip. Featured also needs shipped = 2 and at least one sourced number; otherwise the repo drops to standard. The Judge sees the Analyst's facts, never the raw README. |
| Writer | qwen2.5:14b-instruct | Writes the entry in the shape the site's schema on master expects (see below). Schema version 2: a summary, 2-3 `story` sections with headings specific to the project, an optional `headline` metric, and `drawing.pen`. Version 3 adds `look`, from the Designer. Version 1: five fixed prose fields plus `drawing.pen` and `drawing.motif`. Every text cites fact ids. Code sets slug, links, role, status, order, dates and metric sources. |
| Designer | qwen3:14b + code | Runs inside the Writer stage ([`designer.py`](portfolio_curator/nodes/designer.py)) when the site's schema has `look`. It is told how the site is designed, then picks a colour set nobody wears yet, writes the teaser and the opening text, and says what to draw: a quantity (`crowd`), a percentage (`share`), a comparison (`compare`) or a process (`steps`). It returns fact ids; code reads the numbers from verified metrics, checks that a comparison counts one kind of thing and that each step uses words from the README lines it cites, and falls back to another drawing when one doesn't hold. Texts get up to 3 attempts. If none holds, the project is still published, in plain colours. |
| Fact-checker | code + qwen3:14b | Code checks that every quote appears in the README near its line, that every number in a claim or metric appears in its own quote, that every number in a draft text or heading appears in a verified quote from the same README, that every text cites at least one verified fact, that each text fits the site's length cap, and that no story heading is a generic label (Problem, Results, Overview...). The model then checks that each quote supports its claim. The facts are checked before the Writer starts, so no draft is built on a rejected one; drafts are checked after it. Rejected drafts go back to the Writer up to twice with feedback. Drafts that still fail are dropped. |
| Publisher | none | Uses its own checkout of terminal-portfolio, reset to `origin/master` at the start of the run, and creates a `curator/<date>` branch. Writes the entries, the run log and the eval results, validates with the site's zod schema and runs `npm run build`. Then pushes the branch and opens a PR. It never pushes to master. |

Different model families write and check (qwen2.5 writes, qwen3 checks), so the checker does
not share the writer's blind spots. `gpt-oss-20b` is installed but not used: this GGUF build
returns empty content when given a JSON schema in Ollama 0.33.0, with or without `think`.

### Rules the pipeline follows

- **Hand-written entries are never overwritten.** If an entry for a repo has `"source": "manual"`, the decision is `keep` and the Judge's tier is only logged. An entry belongs to a repo by its code link, its live link or its slug, because some hand-written entries have no code link.
- **Private repos** are read and scored. They are never written, and never named in the run log or PR, unless listed in `filters.private_allowlist`. An allowlisted one gets its live link only, never a code link, and is skipped when it has no live site.
- **Links come from GitHub metadata**, never from model text.
- **Every metric's `source`** is a permalink to the README line at the scanned commit.
- GitHub metadata (commit counts, languages, dates) is context for the models, never a claim. Analyst "metrics" built from it are rejected because no README line contains them.
- If the base branch's schema has no `drawing` field yet, the Publisher drops `drawing` and says so in the PR.
- **The entry shape follows master.** `curator run` and `curator eval` first sync `work/terminal-portfolio` to `origin/master` and read `lib/project-schema.ts` through Node. If it has a `look` field, entries are schema version 3; with only `story`, version 2; otherwise version 1. A site change takes effect on the first run after it merges, with no flag to flip. The run log and eval results record the version as `siteSchemaVersion`.
- **No test-count metrics.** Metrics counting tests, golden cases or validation checks are never shown and don't count as sourced numbers for the Judge ([`rules.is_test_count_metric`](portfolio_curator/rules.py)). Outcome numbers only.

## Security model

| Risk | Control |
|---|---|
| Tokens leaking | Two fine-grained tokens live in the macOS Keychain and are read at runtime ([`keychain.py`](portfolio_curator/keychain.py)). The read token can only read repos. The write token sees only terminal-portfolio (contents and PRs). Tokens reach `gh`/`git` only through the child process environment. Every other subprocess gets a scrubbed environment ([`safe_env.py`](portfolio_curator/safe_env.py)). `git push` runs with `credential.helper=` so git never stores the token. Tokens are never in files, logs or traces. |
| Prompt injection in READMEs | Models have no tools: they return JSON that must match a schema. README text is fenced as untrusted, HTML comments and zero-width characters are blanked, and injection-like phrases are flagged. Claims must quote the README verbatim. Enums are fixed and links come from metadata. The Judge never sees raw README text. See [`untrusted.py`](portfolio_curator/untrusted.py). |
| Models running code | They can't: no node gives model output to a shell, `eval` or a tool. Every subprocess is a fixed argv list, and a test greps for `shell=True`, `os.system`, `eval(` and `exec(`. The only code executed is terminal-portfolio's own build. It is my code, from `origin/master` plus JSON files. |
| Public repo + CI runner | No GitHub Actions runner at all. The job is a launchd agent on my Mac, because Actions can't reach local Ollama, and a self-hosted runner on a public repo would run strangers' PR code. |
| Ollama exposed on the network | `config.toml` refuses any non-loopback Ollama URL. `curator check` and every run fail if Ollama answers on the LAN address. |
| Pushing to master | The branch name is built in code (`curator/<date>`) and checked before push. Also add a branch ruleset on terminal-portfolio that requires a PR for `master` (see Setup). |

## Setup

Requirements: macOS, Python 3.12, [uv](https://docs.astral.sh/uv/), Ollama, `gh`, Node ≥ 23.6 (it imports the site's TypeScript schema natively).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
ollama pull qwen3:14b
ollama pull qwen2.5:14b-instruct
```

**Ollama on loopback only.** The Ollama app binds to `127.0.0.1:11434` by default. Do not set `OLLAMA_HOST=0.0.0.0`. Check with `lsof -iTCP:11434 -sTCP:LISTEN`.

**GitHub tokens.** Create two [fine-grained tokens](https://github.com/settings/personal-access-tokens/new):

| Keychain service | Repository access | Permissions |
|---|---|---|
| `portfolio-curator-github-read` | All repositories | Contents: read-only (Metadata read is automatic) |
| `portfolio-curator-github-write` | Only `terminal-portfolio` | Contents: read and write, Pull requests: read and write |

Store each one. The command prompts for the token, so it never enters shell history:

```bash
security add-generic-password -s portfolio-curator-github-read -a renzorico -w
```

```bash
security add-generic-password -s portfolio-curator-github-write -a renzorico -w
```

**Protect master** (recommended): terminal-portfolio → Settings → Rules → New branch ruleset → target `master` → "Require a pull request before merging" and "Block force pushes".

**Preflight:**

```bash
.venv/bin/curator check
```

## Running

```bash
.venv/bin/curator run              # weekly run: opens a PR
```

```bash
.venv/bin/curator run --dry-run    # writes runs/<date>/content/... locally; no git, no PR
```

`--site PATH` (dry runs only) follows a local terminal-portfolio checkout, as it is, instead of master. Use it to try a site change with the agents before merging.

Options: `--days N` widens the window, `--repos a,b` restricts it to named repos, `--no-pr` commits locally without pushing, and `--no-tracing`.
`--dev-gh-auth` reads GitHub with your `gh` login instead of the Keychain token. It works only with `--dry-run` or `--no-pr`, for development; nothing is pushed.

## Evals

`evals/labels.csv` holds 40 public repos that I labelled by hand (`expected_tier`: featured, standard, archive or skip). Private repos stay out so the file can be public. `curator labels` regenerates the sheet.

```bash
.venv/bin/curator eval
```

This runs the pipeline on exactly those repos, ignoring the date window and without publishing. It writes `evals/results/<date>.json` and `evals/results/latest.json`. The next weekly PR copies `latest.json` to `content/evals/latest.json` on the site.

How to read the results:

- **Tier precision and recall** (`tiers.perTier`): precision is the share of repos the pipeline put in a tier that I also put there; recall is the share of my repos in a tier that the pipeline found. Featured precision matters most, because a wrong featured entry is the costliest mistake.
- **`withinOneTier`**: share of repos within one tier of my label. A one-tier miss (say standard vs archive) is cheap to fix in review.
- **`publishDecision`**: whether a repo should appear at all (any tier vs skip).
- **`confusion`**: rows are my labels, columns are predictions, in the order featured, standard, archive, skip.
- **`claims.unsupportedClaimRate`**: share of the Analyst's claims and metrics that the fact-checker rejected. This measures how often the model makes things up before checking. Published text has no unsupported claims by construction, because failing drafts are dropped. `draftFieldRejections*` shows how often the Writer added unsupported numbers, and whether revisions fixed them.
- **`timing`**: wall time for the whole eval, seconds per repo, and per-node calls and tokens.

To test a Judge or rule change without the hour-long eval, re-score the last eval's saved Analyst facts:

```bash
.venv/bin/curator rejudge
```

It re-fetches READMEs, runs only the Judge (about 5 min) and writes `evals/results/<date>-rejudge.json` with `"mode": "rejudge"`. It leaves `latest.json` alone, because its claim and timing numbers come from the original eval. Run `curator eval` before relying on the change in a PR.

## Tracing

```bash
./scripts/phoenix.sh    # Arize Phoenix on http://127.0.0.1:6006
```

When Phoenix is running, every LangGraph node and model call is traced through OpenInference, with prompts, outputs, tokens and latency, in project `portfolio-curator`. Traces stay in `~/.phoenix` on this Mac. If Phoenix is down, runs continue without tracing. The weekly script starts Phoenix if needed.

## Schedule

```bash
./scripts/install_launchd.sh
```

This installs a LaunchAgent that runs `scripts/run_weekly.sh` every Monday at 09:00 under `caffeinate -i`. If Ollama isn't running, the script starts `ollama serve` bound to 127.0.0.1 and stops it when the job ends, including on failure; an Ollama you started yourself is reused and left running. Phoenix works the same way. The script then runs `curator check`, then `curator eval` (skip it with `CURATOR_WEEKLY_EVAL=0`), then `curator run`. If the Mac was asleep at 09:00, launchd runs the job on wake. It needs you logged in, because the Keychain must be unlocked. Logs go to `logs/<date>.log`.

```bash
launchctl kickstart -k gui/$(id -u)/com.renzorico.portfolio-curator   # run now
```

```bash
launchctl bootout gui/$(id -u)/com.renzorico.portfolio-curator        # uninstall
```

## Output formats

The site's "How this site updates itself" sheet reads these files. Both carry `schemaVersion: 1`. Breaking changes bump the version and are listed here.

**`content/runs/<YYYY-MM-DD>.json`** ([`runlog.py`](portfolio_curator/runlog.py)): one file per run.

| Key | Meaning |
|---|---|
| `runDate`, `startedAt`, `finishedAt`, `durationSeconds`, `window.from/to` | When the run happened, and which pushes it considered |
| `reposSeen[]` | `repo` (or `"private repo"`), `private`, `pushedAt`, `commitsInWindow`, `excluded` (rule or null) |
| `decisions[]` | `repo`, `tier` (featured/standard/archive/skip), `action` (create/update/keep/none), `total` (0-10), `scores.{real_data,shipped,relevance,numbers_with_source,recency}` = `{score, max, by: model\|rule, reason}`, `reason`, `slug` (written entry or null) |
| `rejectedClaims[]` | `repo`, `stage` (analyst/writer), `item` (claim id, metric id or field), `text`, `reason` |
| `nodes[]` | Always six, in pipeline order: `node`, `model` (null if none), `seconds`, `modelSeconds`, `calls`, `promptTokens`, `completionTokens` |
| `totals` | `promptTokens`, `completionTokens`, `modelCalls` |
| `entriesWritten[]`, `build` (`{ok, seconds}` or null), `errors` (count) | Outcome |
| `siteSchemaVersion` | Entry shape written this run: 1 (five prose fields), 2 (`story` + `headline`) or 3 (2 + `look`). Additive; the file's `schemaVersion` stays 1 |

**`content/evals/latest.json`** ([`evals.py`](portfolio_curator/evals.py)): overwritten on each eval. Keys: `evaluatedAt`, `labelSet`, `models`, `siteSchemaVersion`, `tiers` (`accuracy`, `withinOneTier`, `macroF1`, `perTier.<tier>.{precision, recall, f1, support, predicted}`, `confusion`, `publishDecision`), `claims` (see Evals), `timing`, `rows[]` (`repo`, `expected`, `predicted`, `total`, `reason`). Ratios are 0-1, or null when undefined (for example, no predictions in a tier).

## Development

```bash
.venv/bin/pytest -q          # unit tests + zod parity (needs ../terminal-portfolio with node_modules)
```

```bash
.venv/bin/ruff check .
```

`tests/test_schema_parity.py` runs the site's real zod schema through Node on fixtures for every schema version. It reads the checkout's version, then fails if the matching pydantic port ([`schema.py`](portfolio_curator/schema.py): `Project` for version 1, `ProjectV2` for version 2, `ProjectV3` for version 3) disagrees on any fixture, or if the enums drift. The other version's fixtures are skipped. It defaults to `../terminal-portfolio`; set `TERMINAL_PORTFOLIO_DIR` to point at another checkout, for example `work/terminal-portfolio` to test against master.

## Dependencies

| Package | Why |
|---|---|
| `langgraph` | Orchestration: state graph, conditional revision loop |
| `langchain-ollama`, `langchain-core` | Ollama chat client with `format` (JSON schema) and `reasoning=False` (`think: false`); token usage metadata |
| `pydantic` | Model output schemas, schema port, config, run log |
| `arize-phoenix-otel`, `openinference-instrumentation-langchain` | Tracing to local Phoenix |
| `arize-phoenix` (via `uvx`, not in the venv) | The Phoenix server itself |
| `pytest`, `ruff` (dev) | Tests and lint |
