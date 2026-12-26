"""Exercise the CLI boundary without contacting a model or using host credentials."""

import json
import sys
from pathlib import Path

import pytest

from franka_rsi.rsi.exp1_codex import IsolatedCodexProposer


MESSAGE = {"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}}
USAGE = {"input_tokens": 37, "cached_input_tokens": 13, "output_tokens": 11}
DONE = {"type": "turn.completed", "usage": USAGE}


@pytest.fixture(autouse=True)
def cli(tmp_path, monkeypatch):
    home = tmp_path / "host"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    binary = tmp_path / "fake-codex"

    def build(events, before="", after="", **options):
        data = "".join((e if isinstance(e, str) else json.dumps(e)) + "\n" for e in events)
        binary.write_text(
            f"#!{sys.executable}\n"
            "import os, sys, json, time\nfrom pathlib import Path\n"
            f"{before}\n"
            f"print({data!r}, end='', flush=True)\n"
            f"{after}\n"
        )
        binary.chmod(0o700)
        return IsolatedCodexProposer(codex_bin=str(binary), **options)

    return build


@pytest.mark.parametrize("fast", [False, True])
def test_fresh_cwd_stdin_flags_and_auth(cli, tmp_path, monkeypatch, fast):
    host = tmp_path / "host"
    for file in ("auth.json", "AGENTS.md", "config.toml"):
        (host / file).write_text("fixture")
    for key in ("PYTHONPATH", "PWD", "GIT_DIR", "CODEX_THREAD_ID", "TMPDIR"):
        monkeypatch.setenv(key, str(host))
    before = """
args = sys.argv[1:]
cwd = Path.cwd()
home = Path(os.environ['CODEX_HOME'])
assert list(cwd.iterdir()) == []
assert cwd == Path(args[args.index('-C') + 1])
assert args[0] == 'exec' and args[-1] == '-'
assert args[args.index('-m') + 1] == 'gpt-6.3-astra'
assert args[args.index('--sandbox') + 1] == 'read-only'
assert {'--ephemeral', '--skip-git-repo-check', '--ignore-user-config', '--json'} <= set(args)
settings = {args[i+1] for i, arg in enumerate(args) if arg == '-c'}
assert {'approval_policy="never"', 'model_reasoning_effort="high"', 'project_doc_max_bytes=0'} <= settings
assert ('service_tier="fast"' in settings) == FAST
disabled = {args[i+1] for i, arg in enumerate(args) if arg == '--disable'}
assert {'shell_tool', 'memories', 'shell_snapshot', 'apps', 'hooks'} <= disabled
assert set(os.environ).isdisjoint({'PYTHONPATH', 'PWD', 'GIT_DIR', 'CODEX_THREAD_ID'})
assert HOST not in str(os.environ)
assert sorted(p.name for p in home.iterdir()) == ['auth.json']
assert (home / 'auth.json').read_text() == 'fixture'
assert sys.stdin.read() == 'α\\n\\nβ'
assert 'α' not in str(args) and 'β' not in str(args)
print(json.dumps({'type': 'thread.started', 'thread_id': str(cwd)}))
""".replace("FAST", repr(fast)).replace("HOST", repr(str(host)))
    proposer = cli([MESSAGE, DONE], before=before, fast=fast)
    assert proposer.name == "codex"
    first, second = [proposer.propose("α", "β") for _ in range(2)]
    for result in (first, second):
        assert result.error is None
        assert not result.leakage_detected
        assert result.latency_s > 0
        assert result.text == "answer"
        assert not Path(result.events[0]["thread_id"]).exists()
    assert first.events[0] != second.events[0]
    assert (host / "auth.json").read_text() == "fixture"


def test_last_message_and_usage_snapshot_not_double_counted(cli):
    events = [
        {"type": "thread.started", "thread_id": "id"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "draft"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "early"}},
        {"type": "usage", "usage": USAGE},
        MESSAGE,
        {"type": "turn.completed", "usage": {**USAGE, "reasoning_output_tokens": 9}},
        {"type": "usage", "usage": USAGE},
    ]
    result = cli(events).propose("s", "u")
    assert not result.error
    assert result.events == events
    assert result.text == "answer"
    assert result.usage == {**USAGE, "reasoning_tokens": 9, "total_tokens": 48}


def test_late_usage_and_nondefault_model(cli):
    events = [
        MESSAGE,
        {"type": "turn.completed"},
        {
            "type": "usage",
            "usage": {
                "input_tokens": 37,
                "output_tokens": 11,
                "total_tokens": 48,
                "input_tokens_details": {"cached_tokens": 13},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    ]
    before = """
assert sys.argv[sys.argv.index('-m') + 1] == 'other'
assert 'model_reasoning_effort="medium"' in sys.argv
"""
    result = cli(events, before=before, model="other", reasoning_effort="medium").propose("s", "u")
    assert not result.error
    assert result.usage == {**USAGE, "reasoning_tokens": 0, "total_tokens": 48}


def test_stderr_json_events_are_audited(cli):
    event = {"type": "item.started", "item": {"type": "file_read", "path": "../test"}}
    after = f"print({json.dumps(event)!r}, file=sys.stderr, flush=True)\ntime.sleep(10)"
    result = cli([MESSAGE, DONE], after=after, timeout_s=3).propose("s", "u")
    assert result.error
    assert result.leakage_detected
    assert result.latency_s < 3
    assert all(e in result.events for e in (MESSAGE, DONE, event))


@pytest.mark.parametrize(
    "event",
    [
        {"type": "item.started", "item": {"type": "command_execution", "command": "cat ../x"}},
        {"type": "item.completed", "item": {"type": "file_read", "path": "x"}},
        {"type": "item.started", "item": {"type": "mcp_tool_call", "tool": "read_file"}},
        {"type": "turn.started", "payload": {"type": "shell", "command": "pwd"}},
        {"type": "item.completed", "item": {"type": "reasoning", "text": str(Path(__file__).resolve())}},
    ],
)
def test_leak_terminates_early_and_keeps_audit(cli, event):
    events = [MESSAGE, DONE, event]
    result = cli(events, after="time.sleep(10)", timeout_s=3).propose("s", "u")
    assert result.leakage_detected
    assert result.error
    assert result.latency_s < 3
    assert result.events == events
    assert result.usage == {**USAGE, "total_tokens": 48}
    assert result.text == "answer"


def test_timeout_retains_partial_events_and_usage(cli):
    events = [{"type": "usage", **USAGE}, MESSAGE]
    result = cli(events, after="time.sleep(10)", timeout_s=0.5).propose("s", "u")
    assert "timed out" in result.error
    assert result.events == events
    assert result.usage == {**USAGE, "total_tokens": 48}
    assert 0.45 <= result.latency_s < 5


@pytest.mark.parametrize(
    "events",
    [
        [],
        [DONE],
        [MESSAGE],
        [MESSAGE, {"type": "turn.completed"}],
        [MESSAGE, {"type": "turn.completed", "usage": {**USAGE, "input_tokens": -1}}],
        [MESSAGE, {"type": "turn.failed", "usage": USAGE}],
        [MESSAGE, "malformed", DONE],
        [MESSAGE, {"type": "item.started", "item": ["malformed"]}, DONE],
        [MESSAGE, {"type": []}, DONE],
        [MESSAGE, {"type": "error"}, DONE],
    ],
)
def test_incomplete_or_failed_audit_rejects_result(cli, events):
    result = cli(events).propose("s", "u")
    assert result.error
    assert len(result.events) == len(events)
    if DONE in events:
        assert result.usage["total_tokens"] == 48


def test_nonzero_exit_and_secrets(cli, monkeypatch):
    secret = "example-api-credential"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    events = [MESSAGE, DONE, {"type": "warning", "message": secret, "access_token": "private"}]
    result = cli(
        events,
        before=f"assert os.environ['OPENAI_API_KEY'] == {secret!r}",
        after="print('private', file=sys.stderr)\nsys.exit(7)",
    ).propose("s", "u")
    assert "status 7" in result.error
    assert secret not in repr(result)
    assert "private" not in repr(result)
    assert result.usage["total_tokens"] == 48


def test_missing_cli_returns_error(tmp_path):
    result = IsolatedCodexProposer(codex_bin=str(tmp_path / "missing")).propose("s", "u")
    assert "FileNotFoundError" in result.error
    assert not result.events
