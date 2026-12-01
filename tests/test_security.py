import os
import subprocess

import pytest

from portfolio_curator.config import OllamaConfig
from portfolio_curator.keychain import Secret
from portfolio_curator.safe_env import scrubbed_env


def test_secret_never_prints():
    secret = Secret("ghp_example")
    assert "ghp_example" not in repr(secret)
    assert "ghp_example" not in str(secret)
    assert "ghp_example" not in f"{secret}"


def test_subprocess_env_has_no_tokens(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "leak")
    monkeypatch.setenv("GITHUB_TOKEN", "leak")
    env = scrubbed_env()
    assert "leak" not in env.values()
    assert scrubbed_env({"GH_TOKEN": "x"})["GH_TOKEN"] == "x"


def test_remote_ollama_is_refused():
    with pytest.raises(ValueError):
        OllamaConfig(
            base_url="http://192.168.1.20:11434",
            num_ctx=1,
            num_predict=1,
            temperature=0,
            request_timeout_seconds=1,
        )


def test_no_model_output_reaches_a_shell():
    """Nodes must not run shells or eval anything; subprocess only in fixed wrappers."""
    root = os.path.join(os.path.dirname(__file__), "..", "portfolio_curator")
    offenders = subprocess.run(
        ["grep", "-rnE", r"shell=True|os\.system|\beval\(|\bexec\(", root],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assert offenders == ""
