"""Fixed GitHub read functions over the `gh` CLI.

These are the only way the pipeline touches GitHub for reading. Models never
call them: nodes do, with arguments built from GitHub metadata, never from
model output. Every call is a fixed argv list (no shell), and the token is
passed through the child environment only.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import time
from dataclasses import dataclass
from urllib.parse import quote

from portfolio_curator.keychain import Secret
from portfolio_curator.safe_env import scrubbed_env

GH_TIMEOUT_SECONDS = 60
GH_ATTEMPTS = 3
GH_RETRY_SECONDS = 2
REPO_LIST_LIMIT = 400
LAST_PAGE_PATTERN = re.compile(r'[?&]page=(\d+)>; rel="last"')
REPO_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
REPO_LIST_FIELDS = (
    "name,nameWithOwner,isPrivate,isFork,isArchived,pushedAt,homepageUrl,"
    "description,url,primaryLanguage,repositoryTopics"
)


class GitHubError(RuntimeError):
    pass


@dataclass(frozen=True)
class GhResponse:
    status: int
    headers: str
    body: str


class GitHubClient:
    def __init__(self, token: Secret | None) -> None:
        # None means "use whatever `gh` is logged in as" (dry runs during development only).
        self._token = token

    def _env(self) -> dict[str, str]:
        extra = {"GH_TOKEN": self._token.reveal()} if self._token else None
        return scrubbed_env(extra)

    def _run(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        completed = None
        for attempt in range(GH_ATTEMPTS):
            completed = subprocess.run(
                ["gh", *args],
                capture_output=True,
                text=True,
                timeout=GH_TIMEOUT_SECONDS,
                env=self._env(),
                check=False,
            )
            # Retry only transport errors (no HTTP status in stderr); 404 etc. are answers.
            if completed.returncode == 0 or "HTTP " in completed.stderr:
                return completed
            time.sleep(GH_RETRY_SECONDS * (attempt + 1))
        return completed

    def _api(
        self, path: str, *, accept: str | None = None, include_headers: bool = False
    ) -> GhResponse:
        args = ["api", path]
        if accept:
            args += ["-H", f"Accept: {accept}"]
        if include_headers:
            args.append("-i")
        completed = self._run(args)
        if include_headers:
            head, _, body = completed.stdout.partition("\r\n\r\n")
            if not body and "\n\n" in completed.stdout:
                head, _, body = completed.stdout.partition("\n\n")
            status_match = re.match(r"HTTP/\S+ (\d{3})", head)
            status = (
                int(status_match.group(1))
                if status_match
                else (0 if completed.returncode else 200)
            )
            return GhResponse(status=status, headers=head, body=body)
        status = (
            200 if completed.returncode == 0 else _status_from_stderr(completed.stderr)
        )
        return GhResponse(status=status, headers="", body=completed.stdout)

    @staticmethod
    def _check_repo(full_name: str) -> str:
        if not REPO_NAME_PATTERN.match(full_name):
            raise GitHubError(f"refusing unexpected repo name: {full_name!r}")
        return full_name

    def list_repos(self, owner: str) -> list[dict]:
        completed = self._run(
            [
                "repo",
                "list",
                owner,
                "--limit",
                str(REPO_LIST_LIMIT),
                "--json",
                REPO_LIST_FIELDS,
            ]
        )
        if completed.returncode != 0:
            raise GitHubError(f"gh repo list failed: {completed.stderr.strip()[:300]}")
        return json.loads(completed.stdout)

    def readme(self, full_name: str) -> tuple[str, str] | None:
        """(path, text) of the repo's README, or None if it has none."""
        response = self._api(f"repos/{self._check_repo(full_name)}/readme")
        if response.status == 404:
            return None
        if response.status != 200:
            raise GitHubError(
                f"readme fetch failed for {full_name} (status {response.status})"
            )
        payload = json.loads(response.body)
        text = base64.b64decode(payload.get("content", "")).decode(
            "utf-8", errors="replace"
        )
        return payload.get("path", "README.md"), text

    def languages(self, full_name: str) -> dict[str, int]:
        response = self._api(f"repos/{self._check_repo(full_name)}/languages")
        return (
            json.loads(response.body)
            if response.status == 200 and response.body
            else {}
        )

    def head_sha(self, full_name: str) -> str | None:
        response = self._api(f"repos/{self._check_repo(full_name)}/commits/HEAD")
        if response.status != 200:
            return None
        return json.loads(response.body).get("sha")

    def commit_count(self, full_name: str, since_iso: str | None = None) -> int:
        """Commits on the default branch, optionally since a timestamp (Link header trick)."""
        query = "per_page=1" + (f"&since={quote(since_iso)}" if since_iso else "")
        return self._count(f"repos/{self._check_repo(full_name)}/commits?{query}")

    def contributor_count(self, full_name: str, ignore: frozenset[str] = frozenset()) -> int:
        """Human contributors: bots and logins in `ignore` (AI co-authors) don't count."""
        response = self._api(f"repos/{self._check_repo(full_name)}/contributors?per_page=100")
        if response.status != 200 or not response.body.strip():
            return 0
        return sum(
            1
            for person in json.loads(response.body)
            if person.get("type") != "Bot" and person.get("login", "").lower() not in ignore
        )

    def _count(self, path: str) -> int:
        response = self._api(path, include_headers=True)
        if response.status in (204, 404, 409):  # 409: empty repository
            return 0
        if response.status != 200:
            raise GitHubError(
                f"count failed for {path.split('?')[0]} (status {response.status})"
            )
        last_page = LAST_PAGE_PATTERN.search(response.headers)
        if last_page:
            return int(last_page.group(1))
        body = response.body.strip()
        return len(json.loads(body)) if body else 0

    def file_text(self, full_name: str, path: str, ref: str) -> str | None:
        response = self._api(
            f"repos/{self._check_repo(full_name)}/contents/{quote(path)}?ref={quote(ref)}",
            accept="application/vnd.github.raw",
        )
        return response.body if response.status == 200 else None

    def list_dir(self, full_name: str, path: str, ref: str) -> list[dict]:
        response = self._api(
            f"repos/{self._check_repo(full_name)}/contents/{quote(path)}?ref={quote(ref)}"
        )
        return json.loads(response.body) if response.status == 200 else []


def _status_from_stderr(stderr: str) -> int:
    match = re.search(r"HTTP (\d{3})", stderr)
    return int(match.group(1)) if match else 1
