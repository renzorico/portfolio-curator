"""Command line: `curator check | run | eval | rejudge | labels`."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import socket
import sys
import urllib.request
from pathlib import Path

from pydantic import BaseModel

from portfolio_curator import evals, rules, site
from portfolio_curator.config import PROJECT_ROOT, Config, load_config
from portfolio_curator.github import GitHubClient
from portfolio_curator.graph import build_graph
from portfolio_curator.keychain import has_token, read_token
from portfolio_curator.llm import LocalModels, Telemetry
from portfolio_curator.runtime import RUNTIME_KEY, Runtime, utc_now
from portfolio_curator.tracing import setup_tracing

log = logging.getLogger("portfolio_curator")
OLLAMA_PORT = 11434
GRAPH_RECURSION_LIMIT = 50


def _lan_address() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # TEST-NET address: no packet is sent
            return probe.getsockname()[0]
    except OSError:
        return None


def ollama_exposed() -> bool:
    """True if Ollama answers on the LAN address, i.e. it is not bound to 127.0.0.1 only."""
    address = _lan_address()
    if not address or address.startswith("127."):
        return False
    try:
        with socket.create_connection((address, OLLAMA_PORT), timeout=1):
            return True
    except OSError:
        return False


def _installed_models(config: Config) -> set[str]:
    url = f"{config.ollama.base_url}/api/tags"  # base_url is validated as loopback
    with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
        return {model["name"] for model in json.load(response)["models"]}


def cmd_check(config: Config, _args: argparse.Namespace) -> int:
    results: list[tuple[str, bool]] = []
    results.append(("Ollama not reachable from the LAN", not ollama_exposed()))
    try:
        installed = _installed_models(config)
        wanted = set(config.models.model_dump().values())
        results.append((f"models installed: {sorted(wanted)}", wanted <= installed))
    except OSError:
        results.append(("Ollama running on 127.0.0.1", False))
    keychain = config.keychain
    results.append(
        ("Keychain read token", has_token(keychain.read_service, keychain.account))
    )
    results.append(
        ("Keychain write token", has_token(keychain.write_service, keychain.account))
    )
    for tool in ("gh", "git", "node", "npm"):
        results.append((f"{tool} on PATH", shutil.which(tool) is not None))
    for label, ok in results:
        print(f"{'ok ' if ok else 'FAIL'}  {label}")
    return 0 if all(ok for _, ok in results) else 1


def _runtime(
    config: Config,
    args: argparse.Namespace,
    *,
    publish: bool,
    explicit: list[str] | None,
) -> Runtime:
    opens_pr = publish and not getattr(args, "no_pr", False)
    if getattr(args, "dev_gh_auth", False):
        if opens_pr:
            raise SystemExit("--dev-gh-auth is only allowed with --dry-run or --no-pr")
        read_token = None
        log.warning(
            "dev mode: reading GitHub with the gh CLI login, not the Keychain token"
        )
    else:
        read_token = _read(config.keychain.read_service, config)
    write_token = _read(config.keychain.write_service, config) if opens_pr else None
    telemetry = Telemetry()
    return Runtime(
        config=config,
        github=GitHubClient(read_token),
        models=LocalModels(config.ollama, telemetry),
        telemetry=telemetry,
        started_at=utc_now(),
        publish=publish,
        open_pr=not getattr(args, "no_pr", False),
        explicit_repos=explicit,
        write_token=write_token,
    )


def _read(service: str, config: Config):
    return read_token(service, config.keychain.account)


def _guard_ollama() -> None:
    if ollama_exposed():
        raise SystemExit(
            "Ollama answers on the LAN address. Bind it to 127.0.0.1 (see README)."
        )


def _read_site_schema(runtime: Runtime, local_site: Path | None = None) -> None:
    """Write entries in the shape the site expects: master's, or a local checkout's as it is."""
    checkout = local_site or site.sync_checkout(runtime.config)
    runtime.site_checkout = checkout
    runtime.schema_version = site.detect_schema_version(checkout)


def save_local_state(final: dict, runtime: Runtime, kind: str) -> None:
    """Full final state (facts, quotes, drafts) for debugging. runs/ is gitignored: local only."""
    folder = PROJECT_ROOT / "runs" / runtime.run_date
    folder.mkdir(parents=True, exist_ok=True)

    def encode(value: object) -> object:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json", exclude={"readme"})
        raise TypeError(type(value).__name__)

    (folder / f"{kind}-state.json").write_text(json.dumps(final, default=encode, indent=1))


def _invoke(runtime: Runtime) -> dict:
    graph = build_graph()
    return graph.invoke(
        {"errors": [], "revision": 0, "draft_rejections": []},
        config={
            "configurable": {RUNTIME_KEY: runtime},
            "recursion_limit": GRAPH_RECURSION_LIMIT,
            "run_name": "portfolio-curator",
        },
    )


def cmd_run(config: Config, args: argparse.Namespace) -> int:
    if args.site and not args.dry_run:
        raise SystemExit("--site is only allowed with --dry-run")
    _guard_ollama()
    if args.days:
        config = config.model_copy(update={"lookback_days": args.days})
    if not args.no_tracing:
        setup_tracing(config.tracing)
    runtime = _runtime(config, args, publish=not args.dry_run, explicit=None)
    runtime.only_repos = args.repos.split(",") if args.repos else None
    _read_site_schema(runtime, Path(args.site).resolve() if args.site else None)
    final = _invoke(runtime)
    save_local_state(final, runtime, "run")
    print(json.dumps(final.get("publish", {}), indent=2))
    for error in final.get("errors", []):
        log.error("%s failed on %s: %s", error["node"], error["repo"], error["error"])
    return 0


def cmd_eval(config: Config, args: argparse.Namespace) -> int:
    _guard_ollama()
    if not args.no_tracing:
        setup_tracing(config.tracing)
    labels = evals.load_labels()
    if not labels:
        raise SystemExit(
            "evals/labels.csv has no expected_tier values yet; label it first."
        )
    names = sorted(labels)[: args.limit] if args.limit else sorted(labels)
    runtime = _runtime(config, args, publish=False, explicit=names)
    _read_site_schema(runtime)
    final, seconds = evals.timed(_invoke, runtime)
    save_local_state(final, runtime, "eval")
    results = evals.build_results(
        {n: labels[n] for n in names}, final, runtime, seconds
    )
    path = evals.write_results(results)
    print(
        json.dumps({k: results[k] for k in ("tiers", "claims", "timing")}, indent=2)[
            :4000
        ]
    )
    print(f"wrote {path}")
    return 0


def cmd_rejudge(config: Config, args: argparse.Namespace) -> int:
    """Re-score saved eval facts with the current Judge. Minutes, not an hour."""
    _guard_ollama()
    labels = evals.load_labels()
    state_path = Path(args.state) if args.state else evals.latest_eval_state()
    state = evals.load_eval_state(state_path)
    runtime = _runtime(config, args, publish=False, explicit=None)
    final, seconds = evals.timed(evals.rejudge, state, runtime)
    scored = {r.name for r in final["repos"]}
    results = evals.build_results(
        {n: t for n, t in labels.items() if n in scored}, final, runtime, seconds
    )
    results["mode"] = "rejudge"
    results["basedOn"] = str(state_path.relative_to(PROJECT_ROOT))
    path = evals.write_results(results, suffix="-rejudge", latest=False)
    print(json.dumps(results["tiers"], indent=2)[:3000])
    print(f"wrote {path} (latest.json unchanged; run `curator eval` to refresh it)")
    return 0


def cmd_labels(config: Config, args: argparse.Namespace) -> int:
    """Write evals/labels.csv: the public, non-fork repos to label, with hints."""
    token = None if args.dev_gh_auth else _read(config.keychain.read_service, config)
    github = GitHubClient(token)
    repos = [
        m
        for m in github.list_repos(config.owner)
        if not m["isPrivate"] and not m["isFork"]
    ]
    repos = [m for m in repos if m["name"] not in config.filters.exclude_repos]
    repos.sort(key=lambda m: m["pushedAt"], reverse=True)
    if evals.LABELS_PATH.exists() and not args.force:
        raise SystemExit(f"{evals.LABELS_PATH} exists; pass --force to overwrite")
    evals.LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with evals.LABELS_PATH.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "repo",
                "expected_tier",
                "notes",
                "pushed_at",
                "excluded_by_rule",
                "homepage",
                "description",
            ]
        )
        for meta in repos[: args.limit]:
            writer.writerow(
                [
                    meta["name"],
                    "",
                    "",
                    meta["pushedAt"][:10],
                    rules.exclusion_reason(meta, config) or "",
                    meta.get("homepageUrl") or "",
                    (meta.get("description") or "")[:120],
                ]
            )
    print(f"wrote {evals.LABELS_PATH} ({min(len(repos), args.limit)} repos)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="curator", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "check", help="preflight: Ollama binding, models, Keychain tokens, tools"
    )

    run = sub.add_parser("run", help="weekly run: review recent repos and open a PR")
    run.add_argument(
        "--dry-run", action="store_true", help="write files to runs/<date>/ only"
    )
    run.add_argument(
        "--no-pr", action="store_true", help="commit on the branch but don't push"
    )
    run.add_argument("--days", type=int, help="override lookback_days")
    run.add_argument(
        "--repos", help="comma-separated repo names to restrict the window to"
    )
    run.add_argument(
        "--site",
        help="dry runs only: follow this terminal-portfolio checkout instead of master",
    )
    run.add_argument("--no-tracing", action="store_true")
    run.add_argument(
        "--dev-gh-auth",
        action="store_true",
        help="dry runs only: read GitHub with the gh CLI login instead of Keychain",
    )

    ev = sub.add_parser("eval", help="score the pipeline against evals/labels.csv")
    ev.add_argument("--limit", type=int)
    ev.add_argument("--no-tracing", action="store_true")
    ev.add_argument("--dev-gh-auth", action="store_true")

    rj = sub.add_parser(
        "rejudge",
        help="re-run only the Judge on the last eval's saved facts (fast)",
    )
    rj.add_argument("--state", help="path to an eval-state.json (default: latest)")
    rj.add_argument("--dev-gh-auth", action="store_true")

    lab = sub.add_parser("labels", help="write the labelling sheet evals/labels.csv")
    lab.add_argument("--limit", type=int, default=40)
    lab.add_argument("--force", action="store_true")
    lab.add_argument("--dev-gh-auth", action="store_true")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    config = load_config()
    commands = {
        "check": cmd_check,
        "run": cmd_run,
        "eval": cmd_eval,
        "rejudge": cmd_rejudge,
        "labels": cmd_labels,
    }
    return commands[args.command](config, args)


if __name__ == "__main__":
    sys.exit(main())
