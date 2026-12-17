"""CPU-only Modal smoke run: token, image build and Volume all work. No GPU.

Run from the repo root on the host (see modal_runs/README.md):
    uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/smoke.py
"""

import modal

PURPOSE, BUCKET, GPU, TIMEOUT_S = "m0-smoke", "dev", "none", 600

if modal.is_local():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from modal_runs.guard import require

    require(PURPOSE, BUCKET, GPU, TIMEOUT_S)

app = modal.App("forge-m0-smoke", tags={"project": "forge-engine", "purpose": PURPOSE})
volume = modal.Volume.from_name("forge-vol", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, volumes={"/vol": volume}, cpu=2, timeout=TIMEOUT_S, max_containers=1, retries=0)
def smoke() -> dict:
    import datetime as dt
    import platform
    from pathlib import Path

    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = Path("/vol/smoke/m0.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"forge m0 smoke {stamp}\n")
    volume.commit()
    return {"python": platform.python_version(), "wrote": str(out), "utc": stamp}


@app.local_entrypoint()
def main() -> None:
    print(smoke.remote())
