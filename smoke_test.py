"""Synthetic smoke test for blur_chunk.py — covers multi-chunk support.

Builds a fake scrolling page with TWO sensitive chunks at different scroll positions,
plus a similar-but-not-identical decoy. Renders a scrolling video, runs blur_chunk.py
with both crops, and checks:
  - Both sensitive chunks are blurred when fully visible.
  - The decoy is NEVER blurred.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent


def build_page(W: int, page_H: int, rng: np.random.Generator):
    page = (rng.integers(20, 60, size=(page_H, W, 3), dtype=np.uint8))
    for _ in range(80):
        x = rng.integers(0, W - 60)
        y = rng.integers(0, page_H - 60)
        w = rng.integers(20, 120)
        h = rng.integers(20, 120)
        color = tuple(int(c) for c in rng.integers(40, 220, size=3))
        cv2.rectangle(page, (x, y), (x + w, y + h), color, -1)

    # Chunk A: distinctive pattern.
    aw, ah = 200, 120
    ax, ay = 80, 500
    chunk_a = np.zeros((ah, aw, 3), dtype=np.uint8)
    chunk_a[:] = (40, 90, 180)
    cv2.rectangle(chunk_a, (10, 10), (aw - 10, ah - 10), (255, 255, 200), 2)
    cv2.putText(chunk_a, "SECRET-7F3A", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(chunk_a, (aw - 30, ah - 30), 15, (0, 255, 255), -1)
    page[ay:ay + ah, ax:ax + aw] = chunk_a

    # Chunk B: different pattern, different position.
    bw, bh = 220, 140
    bx, by = 60, 1000
    chunk_b = np.zeros((bh, bw, 3), dtype=np.uint8)
    chunk_b[:] = (160, 60, 90)
    cv2.rectangle(chunk_b, (8, 8), (bw - 8, bh - 8), (220, 240, 255), 2)
    cv2.putText(chunk_b, "PRIVATE-K9X", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.line(chunk_b, (12, bh - 20), (bw - 12, bh - 20), (255, 255, 0), 3)
    page[by:by + bh, bx:bx + bw] = chunk_b

    # Decoy: similar palette to chunk A, different content. Must NOT match either.
    dw, dh = 200, 120
    dx, dy = 80, 1700
    decoy = np.zeros((dh, dw, 3), dtype=np.uint8)
    decoy[:] = (50, 100, 170)
    cv2.rectangle(decoy, (10, 10), (dw - 10, dh - 10), (240, 240, 200), 2)
    cv2.putText(decoy, "ROUTE-X4B", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(decoy, (dw - 35, dh - 30), 18, (0, 240, 250), -1)
    page[dy:dy + dh, dx:dx + dw] = decoy

    return page, (ax, ay, aw, ah), (bx, by, bw, bh), (dx, dy, dw, dh)


def render_video(page: np.ndarray, W: int, H: int, n_frames: int, out_path: Path) -> list[int]:
    page_H = page.shape[0]
    max_scroll = page_H - H
    t = np.linspace(0, np.pi, n_frames)
    raw = (1 - np.cos(t)) / 2
    scroll_y = (raw * max_scroll).astype(int).tolist()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (W, H))
    for sy in scroll_y:
        view = page[sy:sy + H, :]
        noise = np.random.randint(-2, 3, size=view.shape, dtype=np.int16)
        view = np.clip(view.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        writer.write(view)
    writer.release()
    return scroll_y


def main() -> int:
    rng = np.random.default_rng(42)
    W, H = 480, 720
    page_H = 2400
    n_frames = 240

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        page, a_rect, b_rect, d_rect = build_page(W, page_H, rng)
        ax, ay, aw, ah = a_rect
        bx, by, bw, bh = b_rect
        dx, dy, dw, dh = d_rect

        crop_a = page[ay:ay + ah, ax:ax + aw]
        crop_b = page[by:by + bh, bx:bx + bw]
        crop_a_path = tmp / "secret.png"
        crop_b_path = tmp / "private.png"
        cv2.imwrite(str(crop_a_path), crop_a)
        cv2.imwrite(str(crop_b_path), crop_b)

        video_path = tmp / "in.mp4"
        scroll_offsets = render_video(page, W, H, n_frames, video_path)

        out_path = tmp / "out.mp4"
        debug_dir = tmp / "debug"

        result = subprocess.run(
            [
                sys.executable, str(HERE / "blur_chunk.py"),
                "--video", str(video_path),
                "--crop", str(crop_a_path), str(crop_b_path),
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

        cap = cv2.VideoCapture(str(out_path))
        a_visible = a_blurred = 0
        b_visible = b_blurred = 0
        d_visible = d_untouched = 0

        for i, scroll in enumerate(scroll_offsets):
            ret, frame = cap.read()
            if not ret:
                break
            view_ay = ay - scroll
            view_by = by - scroll
            view_dy = dy - scroll

            if 0 <= view_ay and view_ay + ah <= H:
                a_visible += 1
                got = frame[view_ay:view_ay + ah, ax:ax + aw].astype(np.int16)
                want = crop_a.astype(np.int16)
                if np.abs(got - want).mean() > 20:
                    a_blurred += 1

            if 0 <= view_by and view_by + bh <= H:
                b_visible += 1
                got = frame[view_by:view_by + bh, bx:bx + bw].astype(np.int16)
                want = crop_b.astype(np.int16)
                if np.abs(got - want).mean() > 20:
                    b_blurred += 1

            if 0 <= view_dy and view_dy + dh <= H:
                d_visible += 1
                got = frame[view_dy:view_dy + dh, dx:dx + dw].astype(np.int16)
                want = page[dy:dy + dh, dx:dx + dw].astype(np.int16)
                if np.abs(got - want).mean() < 10:
                    d_untouched += 1
        cap.release()

        print()
        print(f"chunk A fully visible in {a_visible} frames; blurred in {a_blurred}")
        print(f"chunk B fully visible in {b_visible} frames; blurred in {b_blurred}")
        print(f"decoy   fully visible in {d_visible} frames; UNTOUCHED in {d_untouched}")

        ok = True
        if a_visible == 0 or a_blurred / a_visible < 0.9:
            print("FAIL: chunk A coverage too low")
            ok = False
        if b_visible == 0 or b_blurred / b_visible < 0.9:
            print("FAIL: chunk B coverage too low")
            ok = False
        if d_visible > 0 and d_untouched / d_visible < 0.9:
            print("FAIL: decoy got blurred in too many frames")
            ok = False
        if ok:
            print("PASS")
            return 0
        return 2


if __name__ == "__main__":
    sys.exit(main())
