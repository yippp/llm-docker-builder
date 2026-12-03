"""Check the coding tools without model credentials or network access."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


DEFAULTS = Path(__file__).resolve().parent
PI_COMMANDS = {"fff-health", "todos", "lsp", "bg", "goal", "memory-insights", "powerline"}
PI_SKILLS = {
    "grill-me", "impeccable", "lieflat-less-ai-tone", "renhua",
    "ui-styling", "ui-ux-pro-max", "writing-for-agents",
}


def check_pi(workspace, agent_dir, env):
    marker = workspace / "background-result"
    rpc_requests = [
        {"id": "state", "type": "get_state"},
        {"id": "commands", "type": "get_commands"},
        {"id": "background", "type": "prompt", "message": "/bg printf ready > background-result"},
    ]
    with tempfile.TemporaryFile(mode="w+") as stdout, tempfile.TemporaryFile(mode="w+") as stderr:
        with subprocess.Popen(
            ["pi", "--mode", "rpc", "--no-session"], cwd=workspace, env=env,
            stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, text=True,
        ) as pi:
            try:
                pi.stdin.writelines(json.dumps(request) + "\n" for request in rpc_requests)
                pi.stdin.flush()
                deadline = time.monotonic() + 25
                while not marker.exists() and pi.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                pi.stdin.close()
                pi.wait(timeout=10)
            finally:
                if pi.poll() is None:
                    pi.kill()
                    pi.wait()
            stdout.seek(0)
            stderr.seek(0)
            output, diagnostics = stdout.read(), stderr.read()
            try:
                assert pi.returncode == 0, f"Pi exited with code {pi.returncode}"
                assert "Failed to load extension" not in diagnostics, "Pi extension failed to load"
                messages = [json.loads(line) for line in output.splitlines() if line]
                errors = [message for message in messages if message.get("type") == "extension_error"]
                assert not errors, errors
                responses = {m.get("id"): m for m in messages if m.get("type") == "response"}
                for request in rpc_requests:
                    response = responses.get(request["id"], {})
                    assert response.get("success") is True, (request["id"], response)
                commands = {item["name"] for item in responses["commands"]["data"]["commands"]}
                missing = (PI_COMMANDS | {f"skill:{name}" for name in PI_SKILLS}) - commands
                assert not missing, f"Missing Pi commands: {sorted(missing)}"
                assert marker.is_file() and marker.read_text() == "ready", "Pi background task failed"
            except (AssertionError, KeyError, ValueError):
                print(diagnostics)
                print(output)
                raise

    settings = agent_dir / "settings.json"
    assert settings.read_bytes() == (DEFAULTS / "settings.json").read_bytes()
    user_settings = '{"theme":"dark","enableSkillCommands":false}\n'
    settings.write_text(user_settings)
    subprocess.run(["pi", "--version"], cwd=workspace, env=env, check=True, timeout=15)
    assert settings.read_text() == user_settings


def check_qmd(workspace, env):
    docs = workspace / "docs"
    docs.mkdir()
    (docs / "fixture.md").write_text("# Test document\n\numbrellaceladon is indexed.\n")
    subprocess.run(["qmd", "collection", "add", str(docs), "--name", "smoke"],
                   env=env, check=True, timeout=30)
    matches = subprocess.check_output(["qmd", "search", "umbrellaceladon", "-c", "smoke", "--json"],
                                      env=env, text=True, timeout=30)
    assert any(item["file"] == "qmd://smoke/fixture.md" for item in json.loads(matches)), matches


def main():
    with tempfile.TemporaryDirectory(prefix="check-agent-tools-") as tmp:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        agent_dir = root / "pi-state" / "agent"
        env = dict(os.environ, PI_CODING_AGENT_DIR=str(agent_dir), PI_OFFLINE="1",
                   PI_SKIP_VERSION_CHECK="1", XDG_CONFIG_HOME=str(root / "config"),
                   XDG_CACHE_HOME=str(root / "cache"), XDG_DATA_HOME=str(root / "data"),
                   QMD_CONFIG_DIR=str(root / "config" / "qmd"))
        check_pi(workspace, agent_dir, env)
        check_qmd(workspace, env)
    print("Pi RPC, background tasks, skills, settings and qmd search passed")


if __name__ == "__main__":
    main()
