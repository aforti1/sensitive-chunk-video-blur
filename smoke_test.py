"""Synthetic smoke test for blur_chunk.py.

Builds a fake scrolling page containing one 'sensitive' chunk plus a similar-but-not-
identical decoy. Renders a video where the page scrolls past, then runs blur_chunk.py
and checks (a) the sensitive chunk region was blurred in the anchor frames and (b) the
decoy region was NOT blurred.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent


def build_page(W: int, page_H: int, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return (page_image, sensitive_rect, decoy_rect) where rect is (x, y, w, h)."""
    page = (rng.integers(20, 60, size=(page_H, W, 3), dtype=np.uint8))
    # Add a bunch of background structure so phase correlation has texture.
    for _ in range(80):
        x = rng.integers(0, W - 60)
        y = rng.integers(0, page_H - 60)
        w = rng.integers(20, 120)
        h = rng.integers(20, 120)
        color = tuple(int(c) for c in rng.integers(40, 220, size=3))
        cv2.rectangle(page, (x, y), (x + w, y + h), color, -1)

    # Sensitive chunk: a distinctive deterministic pattern.
    sw, sh = 200, 120
    sx, sy = 80, 600
    chunk = np.zeros((sh, sw, 3), dtype=np.uint8)
    chunk[:] = (40, 90, 180)
    cv2.rectangle(chunk, (10, 10), (sw - 10, sh - 10), (255, 255, 200), 2)
    cv2.putText(chunk, "SECRET-7F3A", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(chunk, (sw - 30, sh - 30), 15, (0, 255, 255), -1)
    page[sy:sy + sh, sx:sx + sw] = chunk

    # Decoy: similar palette and rectangle structure but different content. Should NOT match.
    dw, dh = 200, 120
    dx, dy = 80, 1300
    decoy = np.zeros((dh, dw, 3), dtype=np.uint8)
    decoy[:] = (50, 100, 170)  # similar background tint
    cv2.rectangle(decoy, (10, 10), (dw - 10, dh - 10), (240, 240, 200), 2)
    cv2.putText(decoy, "ROUTE-X4B", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(decoy, (dw - 35, dh - 30), 18, (0, 240, 250), -1)
    page[dy:dy + dh, dx:dx + dw] = decoy

    return page, (sx, sy, sw, sh), (dx, dy, dw, dh)


def render_video(page: np.ndarray, W: int, H: int, n_frames: int, out_path: Path) -> tuple[list[int], list[int]]:
    """Smooth-scroll the page. Returns (per-frame scroll offsets, list of scroll_y per frame)."""
    page_H = page.shape[0]
    max_scroll = page_H - H
    # Ease in, scroll, ease out: simulate touch-drag with momentum.
    t = np.linspace(0, np.pi, n_frames)
    # Smooth sigmoid-like scroll from 0 to max_scroll.
    raw = (1 - np.cos(t)) / 2  # 0 → 1, smooth
    scroll_y = (raw * max_scroll).astype(int).tolist()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (W, H))
    for sy in scroll_y:
        view = page[sy:sy + H, :]
        # Slight per-frame noise so frames aren't bit-identical.
        noise = np.random.randint(-2, 3, size=view.shape, dtype=np.int16)
        view = np.clip(view.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        writer.write(view)
    writer.release()
    return scroll_y, scroll_y


def main() -> int:
    rng = np.random.default_rng(42)
    W, H = 480, 720
    page_H = 2400
    n_frames = 240

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        page, sensitive_rect, decoy_rect = build_page(W, page_H, rng)
        sx, sy, sw, sh = sensitive_rect
        dx, dy, dw, dh = decoy_rect

        # Crop the sensitive chunk from the page as the sample image.
        crop = page[sy:sy + sh, sx:sx + sw]
        crop_path = tmp / "crop.png"
        cv2.imwrite(str(crop_path), crop)

        video_path = tmp / "in.mp4"
        scroll_offsets, _ = render_video(page, W, H, n_frames, video_path)

        out_path = tmp / "out.mp4"
        debug_dir = tmp / "debug"

        # Run the tool non-interactively by piping empty answers for the optional prompts.
        result = subprocess.run(
            [
                sys.executable, str(HERE / "blur_chunk.py"),
                "--video", str(video_path),
                "--crop", str(crop_path),
                "--output", str(out_path),
                "--debug-dir", str(debug_dir),
                "--debug-sample-stride", "5",
            ],
            input="\n\n\n\n\n",
            capture_output=True,
            text=True,
        )
        print("=== STDOUT ===")
        print(result.stdout)
        if result.returncode != 0:
            print("=== STDERR ===")
            print(result.stderr)
            return 1

        # Verify: read the output video, find frames where the sensitive chunk would be
        # fully visible, and confirm the chunk pixels were destroyed (not the original).
        cap = cv2.VideoCapture(str(out_path))
        n_blurred_chunk = 0
        n_decoy_untouched = 0
        n_decoy_visible = 0
        n_chunk_visible = 0

        for i, scroll in enumerate(scroll_offsets):
            ret, frame = cap.read()
            if not ret:
                break
            # Where the sensitive chunk lands in the current view:
            view_sy = sy - scroll
            view_dy = dy - scroll

            if 0 <= view_sy and view_sy + sh <= H:
                n_chunk_visible += 1
                # Compare to original chunk pixels at the same location: if pixelated, mean
                # absolute diff will be large compared to mild render noise.
                got = frame[view_sy:view_sy + sh, sx:sx + sw].astype(np.int16)
                want = crop.astype(np.int16)
                diff = np.abs(got - want).mean()
                if diff > 20:
                    n_blurred_chunk += 1

            if 0 <= view_dy and view_dy + dh <= H:
                n_decoy_visible += 1
                # The decoy region should be untouched by the blur (close to the rendered original).
                got = frame[view_dy:view_dy + dh, dx:dx + dw].astype(np.int16)
                want = page[dy:dy + dh, dx:dx + dw].astype(np.int16)
                diff = np.abs(got - want).mean()
                if diff < 10:  # noise-only difference
                    n_decoy_untouched += 1
        cap.release()

        print()
        print(f"chunk fully visible in {n_chunk_visible} frames, of which {n_blurred_chunk} were blurred")
        print(f"decoy fully visible in {n_decoy_visible} frames, of which {n_decoy_untouched} were UNTOUCHED")

        ok = True
        if n_chunk_visible == 0:
            print("FAIL: chunk was never fully visible in the rendered video (test setup bug)")
            ok = False
        elif n_blurred_chunk / n_chunk_visible < 0.9:
            print("FAIL: chunk wasn't blurred in most of its fully-visible frames")
            ok = False
        if n_decoy_visible > 0 and n_decoy_untouched / n_decoy_visible < 0.9:
            print("FAIL: decoy got blurred in too many frames")
            ok = False
        if ok:
            print("PASS")
            return 0
        return 2


if __name__ == "__main__":
    sys.exit(main())
