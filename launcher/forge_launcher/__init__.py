"""The `forge` command on the host (Windows): runs the real `forge` CLI inside the dev container.

Install once from the repo root:  uv tool install -e ./launcher
Then:  forge build              build the dev container image, then compile the C++ core and CUDA kernels
       forge serve [...]        OpenAI-compatible server on http://127.0.0.1:8000
       forge batch IN OUT [...] batch file (paths relative to the current folder)
       forge dev download-models
       forge shell              a shell in the container
Every other command is passed to `forge` inside the container unchanged.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path, PurePath

IMAGE = "forge-dev:0.1"
LABEL = "project=forge-engine"
REPO = Path(__file__).resolve().parents[2]  # launcher/forge_launcher/__init__.py -> repo root
LOCAL_HOSTS = ("127.0.0.1", "localhost")


def option(args: list[str], name: str, default: str | None = None) -> str | None:
    """Value of `--name X` or `--name=X` in args."""
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def container_url(url: str) -> str:
    """A server on the host's 127.0.0.1 is reachable from a container as host.docker.internal."""
    for host in LOCAL_HOSTS:
        url = url.replace(f"//{host}:", "//host.docker.internal:").replace(f"//{host}/", "//host.docker.internal/")
    return url


def docker_command(argv: list[str], repo: PurePath, cwd: PurePath, tty: bool) -> list[str]:
    """The `docker` command line for `forge <argv>` (pure function, unit-tested)."""
    if argv[:1] == ["build"]:
        return ["docker", "build", "-f", str(repo / "docker" / "Dockerfile.dev"), "-t", IMAGE,
                "--label", LABEL, str(repo)]  # fmt: skip

    cmd = ["docker", "run", "--rm", "--init", "-i", "--label", LABEL, "--gpus", "all"]
    if tty:
        cmd.append("-t")
    cmd += ["-v", "forge-cache:/cache", "-v", f"{repo}:/work"]
    try:  # inside the repo: same relative folder in the container; elsewhere: mount the folder
        rel = PurePath(cwd).relative_to(repo)
        cmd += ["-w", "/work/" + rel.as_posix() if rel.parts else "/work"]
    except ValueError:
        cmd += ["-v", f"{cwd}:/cwd", "-w", "/cwd"]

    args = list(argv)
    command = args[0] if args else ""
    if command in ("serve", "batch"):
        cmd += ["-e", "HF_HUB_OFFLINE=1"]  # models come from the cache volume (`forge dev download-models`)
    if command == "serve":
        port = option(args, "--port", "8000")
        cmd += ["-p", f"127.0.0.1:{port}:{port}", "--name", f"forge-serve-{port}"]
        cmd += ["-e", f"FORGE_PUBLIC_URL=http://127.0.0.1:{port}"]  # what the server tells the user
        if option(args, "--host") is None:
            args += ["--host", "0.0.0.0"]  # inside the container; the published port stays on 127.0.0.1
    if command in ("batch", "explain"):
        url = option(args, "--url")
        if url:
            args = [container_url(a) if a == url or a == f"--url={url}" else a for a in args]
        elif command == "explain":  # explain always asks a running server; by default the one on this host
            args += ["--url", container_url("http://127.0.0.1:8000")]
    if command == "shell":
        return [*cmd, IMAGE, "bash"]
    return [*cmd, IMAGE, "forge", *args]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if shutil.which("docker") is None:
        print("forge: Docker is not on PATH. Install Docker Desktop with the WSL 2 backend.", file=sys.stderr)
        return 2
    if argv[0] != "build":
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
        if not found:
            print(f"forge: image {IMAGE} not found. Run `forge build` first.", file=sys.stderr)
            return 2
    tty = sys.stdin.isatty() and sys.stdout.isatty()
    try:
        rc = subprocess.call(docker_command(argv, REPO, Path.cwd(), tty))
        if argv == ["build"] and rc == 0:  # the image alone is not enough: `forge serve` uses the C++/CUDA path
            rc = subprocess.call(docker_command(["dev", "build"], REPO, REPO, tty))
        return rc
    except KeyboardInterrupt:
        return 130
