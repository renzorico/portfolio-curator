"""Publisher: write entries and the run log on a new branch, build, open a PR.

No model. It never pushes to the base branch: the branch name is built in
code from `branch_prefix` and checked before every push. The write token is
used only for `git push` and `gh pr`, through the child environment, with
git's credential helpers disabled so it is never stored.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from langchain_core.runnables import RunnableConfig

from portfolio_curator.config import PROJECT_ROOT
from portfolio_curator.keychain import Secret
from portfolio_curator.models import Decision, Draft, FactCheck, RepoSnapshot
from portfolio_curator.nodes.common import log, repo_label
from portfolio_curator.runlog import BuildEntry, RunLog, build_run_log
from portfolio_curator.runtime import Runtime, get_runtime, utc_now
from portfolio_curator.safe_env import scrubbed_env
from portfolio_curator.zod_bridge import validate_with_zod

NODE = "publisher"
DRY_RUN_DIR = PROJECT_ROOT / "runs"
EVAL_RESULTS = PROJECT_ROOT / "evals" / "results" / "latest.json"
BUILD_TIMEOUT_SECONDS = 900
GIT_TIMEOUT_SECONDS = 300
NODE_ENV = {"NEXT_TELEMETRY_DISABLED": "1", "CI": "1"}
ASKPASS_SCRIPT = """#!/bin/sh
case "$1" in
  Username*) echo "x-access-token" ;;
  *) printf '%s\\n' "$CURATOR_GIT_TOKEN" ;;
esac
"""


class PublishError(RuntimeError):
    pass


@dataclass
class Outcome:
    written: dict[str, str]  # repo full name -> slug
    entries: dict[str, dict]  # slug -> entry


def _json_text(payload: dict) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _approved(state: dict) -> dict[str, Draft]:
    """Drafts that passed fact-checking and that the rules allow to be written."""
    checks: dict[str, FactCheck] = state.get("checks", {})
    decisions: dict[str, Decision] = state["decisions"]
    repos = {repo.full_name: repo for repo in state["repos"]}
    return {
        name: draft
        for name, draft in state.get("drafts", {}).items()
        if checks.get(name)
        and checks[name].draft_ok
        and decisions[name].action in ("create", "update")
        and repos[name].publishable
    }


def _all_rejections(state: dict) -> list:
    checks: dict[str, FactCheck] = state.get("checks", {})
    seen = set()
    result = []
    for rejection in [r for c in checks.values() for r in c.rejections] + state.get(
        "draft_rejections", []
    ):
        key = (
            rejection.repo,
            rejection.stage,
            rejection.item,
            rejection.text,
            rejection.reason,
        )
        if key not in seen:
            seen.add(key)
            result.append(rejection)
    return result


def _run(
    args: list[str],
    cwd: Path,
    *,
    timeout: int = GIT_TIMEOUT_SECONDS,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=scrubbed_env(extra_env),
        check=False,
    )
    if completed.returncode != 0:
        # Output of git/npm never contains the token (it is only in the env), but keep it short.
        raise PublishError(
            f"{' '.join(args[:3])} failed: {completed.stderr.strip()[-800:]}"
        )
    return completed


def _prepare_checkout(runtime: Runtime, branch: str) -> Path:
    config = runtime.config
    checkout = config.workdir_path
    if not (checkout / ".git").is_dir():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "git",
                "clone",
                f"https://github.com/{config.portfolio_repo}.git",
                str(checkout),
            ],
            cwd=checkout.parent,
        )
    _run(["git", "fetch", "--prune", "origin"], cwd=checkout)
    _run(
        ["git", "checkout", "-B", branch, f"origin/{config.base_branch}"], cwd=checkout
    )
    _run(["git", "reset", "--hard", f"origin/{config.base_branch}"], cwd=checkout)
    _run(["git", "clean", "-fdx", "-e", "node_modules"], cwd=checkout)
    _install_dependencies(checkout)
    return checkout


def _install_dependencies(checkout: Path) -> None:
    """`npm ci` when node_modules is missing or package-lock.json changed since the last install."""
    lock_hash = hashlib.sha256((checkout / "package-lock.json").read_bytes()).hexdigest()
    marker = checkout / "node_modules" / ".curator-lock-sha256"
    if marker.is_file() and marker.read_text() == lock_hash:
        return
    _run(["npm", "ci", "--no-audit", "--no-fund"], cwd=checkout,
         timeout=BUILD_TIMEOUT_SECONDS, extra_env=NODE_ENV)
    marker.write_text(lock_hash)


def _validate_entries(
    checkout: Path, entries: dict[str, dict]
) -> tuple[dict[str, dict], list[str]]:
    """Validate with the checkout's own zod schema. Drop `drawing` if that schema predates it."""
    notes: list[str] = []
    if not entries:
        return entries, notes
    report = validate_with_zod(checkout, list(entries.values()))
    if not report.supports_drawing:
        notes.append("base branch schema has no `drawing`; drawings omitted")
        entries = {
            slug: {k: v for k, v in e.items() if k != "drawing"}
            for slug, e in entries.items()
        }
        report = validate_with_zod(checkout, list(entries.values()))
    valid = {}
    for (slug, entry), result in zip(entries.items(), report.results, strict=True):
        if result.ok:
            valid[slug] = entry
        else:
            notes.append(f"{slug} failed zod validation: {result.issues[:3]}")
    return valid, notes


def _build(checkout: Path) -> BuildEntry:
    started = time.perf_counter()
    try:
        _run(
            ["npm", "run", "build"],
            cwd=checkout,
            timeout=BUILD_TIMEOUT_SECONDS,
            extra_env=NODE_ENV,
        )
    except PublishError as error:
        log.error("build failed: %s", error)
        return BuildEntry(ok=False, seconds=round(time.perf_counter() - started, 1))
    return BuildEntry(ok=True, seconds=round(time.perf_counter() - started, 1))


def _push_and_open_pr(
    runtime: Runtime, checkout: Path, branch: str, body: str, title: str
) -> str:
    config = runtime.config
    if not branch.startswith(config.branch_prefix) or branch == config.base_branch:
        raise PublishError(f"refusing to push to {branch!r}")
    token: Secret | None = runtime.write_token
    if token is None:
        raise PublishError("no write token; run with Keychain tokens configured")

    with tempfile.TemporaryDirectory() as tmp:
        askpass = Path(tmp) / "askpass.sh"
        askpass.write_text(ASKPASS_SCRIPT)
        askpass.chmod(stat.S_IRWXU)
        git_env = {"GIT_ASKPASS": str(askpass), "CURATOR_GIT_TOKEN": token.reveal()}
        _run(
            [
                "git",
                "-c",
                "credential.helper=",
                "push",
                "--force",
                f"https://github.com/{config.portfolio_repo}.git",
                f"HEAD:refs/heads/{branch}",
            ],
            cwd=checkout,
            extra_env=git_env,
        )

    gh_env = {"GH_TOKEN": token.reveal()}
    existing = subprocess.run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            config.portfolio_repo,
            "--head",
            branch,
            "--state",
            "open",
            "--json",
            "url",
            "--jq",
            ".[0].url",
        ],
        capture_output=True,
        text=True,
        env=scrubbed_env(gh_env),
        check=False,
    ).stdout.strip()
    if existing:
        subprocess.run(
            [
                "gh",
                "pr",
                "edit",
                existing,
                "--repo",
                config.portfolio_repo,
                "--body-file",
                "-",
            ],
            input=body,
            capture_output=True,
            text=True,
            env=scrubbed_env(gh_env),
            check=False,
        )
        return existing
    created = subprocess.run(
        [
            "gh",
            "pr",
            "create",
            "--repo",
            config.portfolio_repo,
            "--base",
            config.base_branch,
            "--head",
            branch,
            "--title",
            title,
            "--body-file",
            "-",
        ],
        input=body,
        capture_output=True,
        text=True,
        env=scrubbed_env(gh_env),
        check=False,
    )
    if created.returncode != 0:
        raise PublishError(f"gh pr create failed: {created.stderr.strip()[-500:]}")
    return created.stdout.strip().splitlines()[-1]


def pr_body(run_log: RunLog, notes: list[str], evals_included: bool) -> str:
    lines = [
        f"Weekly portfolio review for {run_log.runDate}, proposed by "
        "[portfolio-curator](https://github.com/renzorico/portfolio-curator). "
        "Local models only; nothing merges without review.",
        "",
        "| Repo | Tier | Action | Score |",
        "|---|---|---|---|",
    ]
    for decision in run_log.decisions:
        lines.append(
            f"| {decision.repo} | {decision.tier} | {decision.action} | "
            f"{decision.total}/10 ({decision.reason}) |"
        )
    lines += [
        "",
        f"- Repos seen: {len(run_log.reposSeen)}; entries written: "
        f"{', '.join(run_log.entriesWritten) or 'none'}",
        f"- Claims rejected by the fact-checker: {len(run_log.rejectedClaims)}",
        f"- Duration: {run_log.durationSeconds / 60:.1f} min; model calls: "
        f"{run_log.totals['modelCalls']}; tokens: {run_log.totals['promptTokens']} in / "
        f"{run_log.totals['completionTokens']} out",
        "- Models: "
        + ", ".join(f"{n.node}={n.model}" for n in run_log.nodes if n.model),
        f"- Build: {'passed' if run_log.build and run_log.build.ok else 'not run'}",
        f"- Eval results: {'content/evals/latest.json' if evals_included else 'not included'}",
        f"- Full log: `content/runs/{run_log.runDate}.json`",
    ]
    if notes:
        lines += ["", "Notes:"] + [f"- {note}" for note in notes]
    lines += ["", "🤖 Generated with portfolio-curator (LangGraph + Ollama)"]
    return "\n".join(lines)


def _finish_log(
    state: dict, runtime: Runtime, written: dict[str, str], build: BuildEntry | None
) -> RunLog:
    return build_run_log(
        repos=state["repos"],
        decisions=state["decisions"],
        rejections=_all_rejections(state),
        written=written,
        telemetry=runtime.telemetry,
        started_at=runtime.started_at,
        finished_at=utc_now(),
        window_start=runtime.window_start,
        build=build,
        errors=len(state.get("errors", [])),
    )


def _write_files(
    root: Path, entries: dict[str, dict], run_log: RunLog, evals: Path | None
) -> None:
    projects = root / "content" / "projects"
    runs = root / "content" / "runs"
    projects.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)
    for slug, entry in entries.items():
        (projects / f"{slug}.json").write_text(_json_text(entry))
    (runs / f"{run_log.runDate}.json").write_text(
        _json_text(run_log.model_dump(mode="json"))
    )
    if evals is not None:
        target = root / "content" / "evals"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(evals, target / "latest.json")


def publisher(state: dict, config: RunnableConfig) -> dict:
    runtime = get_runtime(config)
    started = time.perf_counter()
    repos: dict[str, RepoSnapshot] = {r.full_name: r for r in state["repos"]}
    approved = _approved(state)
    entries = {draft.entry["slug"]: draft.entry for draft in approved.values()}
    written = {name: draft.entry["slug"] for name, draft in approved.items()}
    evals = EVAL_RESULTS if EVAL_RESULTS.is_file() else None
    notes: list[str] = []

    if not runtime.publish:
        out = DRY_RUN_DIR / runtime.run_date
        runtime.telemetry.record_node_time(NODE, time.perf_counter() - started)
        run_log = _finish_log(state, runtime, written, None)
        _write_files(out, entries, run_log, evals)
        log.info("dry run: wrote %s", out)
        return {"publish": {"mode": "dry-run", "path": str(out)}}

    branch = f"{runtime.config.branch_prefix}{runtime.run_date}"
    checkout = _prepare_checkout(runtime, branch)
    entries, notes = _validate_entries(checkout, entries)
    written = {name: slug for name, slug in written.items() if slug in entries}
    # The site validates content/runs/*.json during its own build, so the log it
    # builds with needs a build object. This provisional one is replaced with the
    # real result below, and nothing is committed if the build fails.
    provisional = BuildEntry(ok=False, seconds=0.0)
    _write_files(
        checkout, entries, _finish_log(state, runtime, written, provisional), evals
    )
    build = _build(checkout)
    runtime.telemetry.record_node_time(NODE, time.perf_counter() - started)
    run_log = _finish_log(state, runtime, written, build)
    _write_files(checkout, entries, run_log, evals)
    if not build.ok:
        raise PublishError("npm run build failed; no PR opened. See the log above.")

    _run(["git", "add", "content"], cwd=checkout)
    changed = (
        subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=checkout,
            env=scrubbed_env(),
            check=False,
        ).returncode
        != 0
    )
    if not changed:
        return {"publish": {"mode": "pr", "url": None, "note": "nothing changed"}}
    summary = ", ".join(sorted(entries)) or "run log only"
    _run(
        [
            "git",
            "commit",
            "-m",
            f"content(curator): weekly review {runtime.run_date}\n\n"
            f"Entries: {summary}.\nGenerated by portfolio-curator with local models.",
        ],
        cwd=checkout,
    )
    body = pr_body(run_log, notes, evals is not None)
    title = f"Curator: weekly portfolio review {runtime.run_date}"
    url = (
        _push_and_open_pr(runtime, checkout, branch, body, title)
        if runtime.open_pr
        else None
    )
    for name in written:
        log.info("published %s", repo_label(repos[name]))
    return {"publish": {"mode": "pr", "url": url, "branch": branch, "notes": notes}}

