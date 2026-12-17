"""Walkthrough video of the site and the README GIF, recorded with Playwright from the static pages.

    uv run --python 3.12 --no-project --with playwright==1.66.0 --with imageio-ffmpeg==0.8.2 \
        python -m bench.walkthrough [--chromium PATH]

Plays the "Memory pressure" replay, switches to "Mixed lanes", scrolls the results page and the how-it-works
page. Writes assets/walkthrough.mp4 (H.264, 1440x900) and assets/replay.gif (the first replay segment,
960 px wide, 12 frames per second). The raw WebM stays in workdirs/walkthrough/ (not committed).
Runs on the host (it only opens local files), not in the dev container.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "site"
OUT = REPO / "assets"
RAW = REPO / "workdirs" / "walkthrough"
SIZE = {"width": 1440, "height": 900}
GIF_SECONDS = (1.0, 11.0)  # the part of the video that becomes the GIF: the pressure replay playing
VIDEO_START_S = 0.5  # skip the blank white page before the first paint


def record(chromium: str | None) -> Path:
    from playwright.sync_api import sync_playwright

    RAW.mkdir(parents=True, exist_ok=True)
    for old in RAW.glob("*.webm"):
        old.unlink()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=chromium) if chromium else p.chromium.launch()
        ctx = browser.new_context(viewport=SIZE, record_video_dir=str(RAW), record_video_size=SIZE)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((SITE / "index.html").as_uri() + "?run=pressure&autoplay=1")
        page.wait_for_timeout(12_000)
        page.click("#picker button[data-name='lanes']")
        page.wait_for_timeout(500)
        # The new replay starts by itself (autoplay=1 stays in the URL); a blind click on #play would pause it.
        if page.inner_text("#play").strip() == "Play":
            page.click("#play")
        page.wait_for_timeout(8_000)
        if page.inner_text("#play").strip() != "Pause":
            raise SystemExit("the Mixed lanes replay is not playing during its segment of the video")
        page.goto((SITE / "results.html").as_uri())
        page.wait_for_timeout(1_500)
        for _ in range(14):
            page.mouse.wheel(0, 380)
            page.wait_for_timeout(550)
        page.goto((SITE / "how.html").as_uri())
        page.wait_for_timeout(3_000)
        video = page.video.path()
        ctx.close()  # finishes writing the video
        browser.close()
    if errors:
        raise SystemExit(f"page errors while recording: {errors}")
    return Path(video)


def convert(webm: Path) -> None:
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    OUT.mkdir(parents=True, exist_ok=True)
    common = [ff, "-y", "-loglevel", "error", "-ss", str(VIDEO_START_S), "-i", str(webm), "-map_metadata", "-1"]
    subprocess.run([*common, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart",
                    "-an", str(OUT / "walkthrough.mp4")], check=True)  # fmt: skip
    start, end = GIF_SECONDS
    gif_filter = ("fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                  "[b][p]paletteuse=dither=bayer:bayer_scale=4")  # fmt: skip
    subprocess.run([ff, "-y", "-loglevel", "error", "-ss", str(start), "-t", str(end - start), "-i", str(webm),
                    "-map_metadata", "-1", "-vf", gif_filter, str(OUT / "replay.gif")], check=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chromium", help="browser executable, if Playwright's own download does not match")
    a = ap.parse_args()
    webm = record(a.chromium)
    convert(webm)
    print(f"wrote {OUT / 'walkthrough.mp4'} and {OUT / 'replay.gif'}")


if __name__ == "__main__":
    main()
