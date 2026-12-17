"""The host launcher's docker command lines (pure function; Windows paths simulated)."""

from pathlib import PureWindowsPath

import forge_launcher
from forge_launcher import container_url, docker_command  # on the path via pytest's pythonpath (pyproject.toml)

REPO = PureWindowsPath(r"D:\src\forge-engine")


def run(argv, cwd=REPO, tty=False):
    return docker_command(argv, REPO, PureWindowsPath(cwd), tty)


def test_serve_publishes_on_localhost_only_and_binds_inside():
    cmd = run(["serve", "--model", "qwen3-0.6b", "--port", "8123"])
    assert cmd[cmd.index("-p") + 1] == "127.0.0.1:8123:8123"
    assert cmd[-2:] == ["--host", "0.0.0.0"]
    assert "HF_HUB_OFFLINE=1" in cmd and "project=forge-engine" in cmd
    assert "FORGE_PUBLIC_URL=http://127.0.0.1:8123" in cmd
    assert cmd[cmd.index("forge-dev:0.1") + 1 :] == [
        "forge", "serve", "--model", "qwen3-0.6b", "--port", "8123", "--host", "0.0.0.0",
    ]  # fmt: skip


def test_serve_default_port_and_explicit_host_kept():
    cmd = run(["serve", "--host=0.0.0.0"])
    assert "127.0.0.1:8000:8000" in cmd
    assert cmd.count("--host=0.0.0.0") == 1 and "--host" not in cmd


def test_repo_and_cache_mounted_and_workdir_follows_cwd():
    cmd = run(["batch", "in.jsonl", "out.jsonl"], cwd=REPO / "bench" / "data")
    assert f"{REPO}:/work" in cmd and "forge-cache:/cache" in cmd
    assert cmd[cmd.index("-w") + 1] == "/work/bench/data"


def test_folder_outside_repo_is_mounted_at_cwd():
    cmd = run(["batch", "in.jsonl", "out.jsonl"], cwd=r"D:\jobs")
    assert r"D:\jobs:/cwd" in cmd and cmd[cmd.index("-w") + 1] == "/cwd"


def test_batch_url_on_host_localhost_is_rewritten():
    cmd = run(["batch", "a", "b", "--url", "http://127.0.0.1:8000"])
    assert cmd[-1] == "http://host.docker.internal:8000"
    assert container_url("http://localhost:9000/v1") == "http://host.docker.internal:9000/v1"
    assert container_url("http://example.org:1") == "http://example.org:1"


def test_build_and_shell():
    build = run(["build"])
    assert build[:2] == ["docker", "build"] and build[-1] == str(REPO)
    assert run(["shell"], tty=True)[-2:] == ["forge-dev:0.1", "bash"]
    assert "-t" in run(["shell"], tty=True)


def test_build_also_compiles_the_core(monkeypatch):
    calls = []
    monkeypatch.setattr(forge_launcher.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(forge_launcher.subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert forge_launcher.main(["build"]) == 0
    assert calls[0][:2] == ["docker", "build"]
    assert calls[1][:2] == ["docker", "run"] and calls[1][-3:] == ["forge", "dev", "build"]


def test_failed_image_build_stops_there(monkeypatch):
    calls = []
    monkeypatch.setattr(forge_launcher.shutil, "which", lambda name: "docker")
    monkeypatch.setattr(forge_launcher.subprocess, "call", lambda cmd: calls.append(cmd) or 1)
    assert forge_launcher.main(["build"]) == 1 and len(calls) == 1


def test_explain_reaches_the_server_on_the_host():
    assert run(["explain", "chatcmpl-1"])[-3:] == ["chatcmpl-1", "--url", "http://host.docker.internal:8000"]
    assert run(["explain", "x", "--url", "http://localhost:9000"])[-1] == "http://host.docker.internal:9000"
    assert run(["explain", "x", "--url", "http://example.org:1"])[-1] == "http://example.org:1"
