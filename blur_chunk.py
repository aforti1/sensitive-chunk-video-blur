#!/usr/bin/env python3
"""
Anchor-and-propagate blur for a fixed sensitive chunk in a scrolling screen-recording video.

Pass 1: scan every frame with strict pixel-level template matching. High-confidence matches
(strictly above the threshold AND fully inside the frame) become "anchors". Anchors are
grouped into clusters with a small gap tolerance, and clusters below a minimum size are
discarded as likely false positives.

Pass 2: from each cluster's first/last anchor, propagate outward by estimating page
translation via phase correlation on a ROI around the chunk's last known position. Stop
propagating as soon as confidence collapses or the chunk has scrolled off-screen. NEVER
re-search the whole frame in uncertain regions: that's how look-alike map tiles get
falsely blurred.

False negatives are cheap (the next anchor cluster recovers). False positives are
expensive (a wrong anchor propagates a misplaced blur). Defaults pick the conservative
direction.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


# ----------------------------- data classes -----------------------------------


@dataclass
class Anchor:
    frame_idx: int
    x: int
    y: int
    score: float


@dataclass
class Position:
    x: float
    y: float
    source: str  # 'anchor' | 'anchor_gap' | 'prop_fwd' | 'prop_back'


@dataclass
class Chunk:
    name: str
    template_gray: np.ndarray
    anchors: list = None  # list[Anchor]
    clusters: list = None  # list[list[Anchor]]
    all_scores: list = None  # list[(frame_idx, score, x, y)]
    positions: dict = None  # dict[int, Position]

    def __post_init__(self):
        if self.anchors is None:
            self.anchors = []
        if self.clusters is None:
            self.clusters = []
        if self.all_scores is None:
            self.all_scores = []
        if self.positions is None:
            self.positions = {}

    @property
    def tw(self) -> int:
        return self.template_gray.shape[1]

    @property
    def th(self) -> int:
        return self.template_gray.shape[0]


# ----------------------------- CLI / prompting --------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Blur a fixed sensitive chunk in a scrolling screen-recording video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video", help="Path to input video.")
    p.add_argument(
        "--crop",
        nargs="+",
        help=(
            "One or more sample crop images of sensitive chunks. Each crop runs its own "
            "independent anchor-and-propagate pipeline; all of their blurs are applied "
            "to each frame in a single output pass."
        ),
    )
    p.add_argument("--output", help="Output video path. Default: <input>_blurred<ext>.")
    p.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help=(
            "Match score required for a frame to qualify as an anchor (TM_CCOEFF_NORMED). "
            "Strict by design: false positives are far more harmful than false negatives. "
            "Consider 0.97 if you see Strava map tiles sneaking through."
        ),
    )
    p.add_argument(
        "--gap-tol",
        type=int,
        default=3,
        help="Max gap (frames) between anchors that still join the same cluster.",
    )
    p.add_argument(
        "--min-cluster",
        type=int,
        default=3,
        help="Minimum anchors in a cluster for it to be trusted (rejects single-frame flukes).",
    )
    p.add_argument(
        "--phase-conf-min",
        type=float,
        default=0.15,
        help=(
            "Minimum phase-correlation peak response to accept a translation estimate "
            "when the chunk is mostly off-screen and partial-template validation is "
            "unreliable on the tiny visible sliver."
        ),
    )
    p.add_argument(
        "--partial-match-min",
        type=float,
        default=0.70,
        help=(
            "Minimum partial-template match score for accepting a propagation step. "
            "Validated on every step (not just on phase-correlation failure) to catch "
            "drift from UI-chrome contamination in the phase-correlation ROI."
        ),
    )
    p.add_argument(
        "--partial-search",
        type=int,
        default=32,
        help="Search window (px) around predicted position for the partial-template validator.",
    )
    p.add_argument(
        "--mostly-offscreen-frac",
        type=float,
        default=0.30,
        help=(
            "When visible chunk fraction falls below this, treat partial-template match "
            "as unreliable and fall back to phase correlation alone."
        ),
    )
    p.add_argument(
        "--back-buffer",
        type=int,
        default=400,
        help="Max frames to buffer per cluster for backward propagation.",
    )
    p.add_argument(
        "--padding",
        type=int,
        default=8,
        help="Pixels of padding added around the matched region before blurring.",
    )
    p.add_argument(
        "--method",
        choices=["pixelate", "gaussian"],
        default="pixelate",
        help="Blur method. Pixelation is preferred (less reversible).",
    )
    p.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="Pixel block size for pixelation.",
    )
    p.add_argument(
        "--blur-strength",
        type=int,
        default=51,
        help="Gaussian kernel size (odd) for the gaussian method.",
    )
    p.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.4,
        help="EMA smoothing factor for propagated positions (anchors are never smoothed).",
    )
    p.add_argument(
        "--min-visible-frac",
        type=float,
        default=0.02,
        help="Stop propagation once the chunk's visible area falls below this fraction.",
    )
    p.add_argument(
        "--debug-dir",
        help="If set, write sample annotated frames and a per-frame CSV here for tuning.",
    )
    p.add_argument(
        "--debug-sample-stride",
        type=int,
        default=10,
        help="In debug mode, save one annotated frame every N frames within blurred ranges.",
    )
    return p.parse_args()


def prompt_for_missing(args: argparse.Namespace) -> argparse.Namespace:
    def _ask(label: str) -> str:
        return input(label).strip().strip('"').strip("'")

    if not args.video:
        args.video = _ask("Path to input video: ")
    if not args.crop:
        print("Enter crop image paths (one per line, blank line to finish):")
        crops: list[str] = []
        while True:
            ans = _ask(f"  crop #{len(crops) + 1}: ")
            if not ans:
                if not crops:
                    print("  At least one crop is required.")
                    continue
                break
            crops.append(ans)
        args.crop = crops
    if not args.output:
        ans = _ask(
            "Output path (blank to use <input>_blurred<ext>): "
        )
        if ans:
            args.output = ans
        else:
            p = Path(args.video)
            args.output = str(p.with_name(p.stem + "_blurred" + p.suffix))

    # Optional tweaks
    ans = _ask(
        f"Blur method [{args.method}] (pixelate/gaussian, blank to keep): "
    )
    if ans:
        if ans not in ("pixelate", "gaussian"):
            print(f"  Unknown method '{ans}', keeping {args.method}.")
        else:
            args.method = ans

    ans = _ask(
        f"Padding margin in pixels [{args.padding}] (blank to keep): "
    )
    if ans:
        try:
            args.padding = int(ans)
        except ValueError:
            print(f"  Invalid integer, keeping {args.padding}.")

    if args.method == "pixelate":
        ans = _ask(f"Pixelation block size [{args.block_size}] (blank to keep): ")
        if ans:
            try:
                args.block_size = max(2, int(ans))
            except ValueError:
                print(f"  Invalid integer, keeping {args.block_size}.")
    else:
        ans = _ask(
            f"Gaussian kernel size (odd) [{args.blur_strength}] (blank to keep): "
        )
        if ans:
            try:
                v = int(ans)
                args.blur_strength = v if v % 2 == 1 else v + 1
            except ValueError:
                print(f"  Invalid integer, keeping {args.blur_strength}.")

    return args


# ----------------------------- geometry helpers -------------------------------


def visible_fraction(x: float, y: float, tw: int, th: int, W: int, H: int) -> float:
    vx0 = max(0, int(round(x)))
    vy0 = max(0, int(round(y)))
    vx1 = min(W, int(round(x)) + tw)
    vy1 = min(H, int(round(y)) + th)
    area = max(0, vx1 - vx0) * max(0, vy1 - vy0)
    if tw * th == 0:
        return 0.0
    return area / (tw * th)


def is_visible(
    x: float, y: float, tw: int, th: int, W: int, H: int, min_frac: float
) -> bool:
    return visible_fraction(x, y, tw, th, W, H) >= min_frac


def clip_to_frame(
    x: float, y: float, tw: int, th: int, W: int, H: int, padding: int
) -> Optional[tuple[int, int, int, int]]:
    x0 = int(round(x)) - padding
    y0 = int(round(y)) - padding
    x1 = int(round(x)) + tw + padding
    y1 = int(round(y)) + th + padding
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(W, x1)
    y1 = min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1 - x0, y1 - y0


# ----------------------------- pass 1: anchors --------------------------------


def scan_anchors_multi(
    video_path: str, chunks: list[Chunk], threshold: float
) -> tuple[int, int, int, float]:
    """Pass 1 for all chunks in a single video read.

    Mutates each chunk in place: fills .anchors and .all_scores. Returns video metadata.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    for c in chunks:
        if c.th > H or c.tw > W:
            cap.release()
            raise SystemExit(
                f"Sample crop '{c.name}' ({c.tw}x{c.th}) is larger than the video "
                f"frame ({W}x{H}). The crop must be a sub-region at the same resolution "
                "as the recording."
            )

    fidx = 0
    report_every = max(1, n_frames // 50) if n_frames > 0 else 100

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for c in chunks:
            res = cv2.matchTemplate(gray, c.template_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            c.all_scores.append(
                (fidx, float(max_val), int(max_loc[0]), int(max_loc[1]))
            )
            if max_val >= threshold:
                c.anchors.append(
                    Anchor(
                        frame_idx=fidx,
                        x=int(max_loc[0]),
                        y=int(max_loc[1]),
                        score=float(max_val),
                    )
                )
        fidx += 1
        if fidx % report_every == 0:
            denom = n_frames if n_frames > 0 else fidx
            totals = ", ".join(f"{c.name}:{len(c.anchors)}" for c in chunks)
            print(
                f"  Pass 1: {fidx}/{denom} frames scanned (anchors so far — {totals})",
                flush=True,
            )

    cap.release()
    if n_frames <= 0:
        n_frames = fidx
    return n_frames, W, H, fps


def form_clusters(
    anchors: list[Anchor], gap_tol: int, min_size: int
) -> list[list[Anchor]]:
    if not anchors:
        return []
    clusters: list[list[Anchor]] = []
    cur = [anchors[0]]
    for a in anchors[1:]:
        # Allow up to gap_tol frames of non-anchor between two members.
        if a.frame_idx - cur[-1].frame_idx <= gap_tol + 1:
            cur.append(a)
        else:
            clusters.append(cur)
            cur = [a]
    clusters.append(cur)
    return [c for c in clusters if len(c) >= min_size]


# ----------------------------- translation estimate ---------------------------


def estimate_translation(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    x: float,
    y: float,
    tw: int,
    th: int,
    extra: int = 60,
) -> tuple[float, float, float]:
    """Phase-correlate a ROI around the chunk's last known position.

    Returns (dx, dy, response). (dx, dy) is the shift such that
    curr_gray ≈ prev_gray translated by (dx, dy). Apply it to the chunk position.
    """
    H, W = prev_gray.shape
    x0 = max(0, int(round(x)) - extra)
    y0 = max(0, int(round(y)) - extra)
    x1 = min(W, int(round(x)) + tw + extra)
    y1 = min(H, int(round(y)) + th + extra)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return 0.0, 0.0, 0.0
    a = prev_gray[y0:y1, x0:x1].astype(np.float32)
    b = curr_gray[y0:y1, x0:x1].astype(np.float32)
    rh, rw = a.shape
    hann = cv2.createHanningWindow((rw, rh), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, hann)
    return float(dx), float(dy), float(response)


def partial_match_score(
    frame_gray: np.ndarray,
    template_gray: np.ndarray,
    x: int,
    y: int,
    search: int = 24,
) -> tuple[float, int, int]:
    """Search a small window around (x, y) for the visible portion of the template.

    Used as the fallback when phase correlation reports a weak signal. Returns
    (best_score, abs_x_of_full_template_top_left, abs_y).
    """
    H, W = frame_gray.shape
    th, tw = template_gray.shape

    # Visible sub-template at the predicted (x, y).
    vt_x0 = max(0, -x)
    vt_y0 = max(0, -y)
    vt_x1 = tw - max(0, (x + tw) - W)
    vt_y1 = th - max(0, (y + th) - H)
    if vt_x1 - vt_x0 < 24 or vt_y1 - vt_y0 < 24:
        return 0.0, x, y
    sub_template = template_gray[vt_y0:vt_y1, vt_x0:vt_x1]
    sh, sw = sub_template.shape

    # Search ROI around predicted absolute position of sub-template.
    pred_sx = max(0, x + vt_x0)
    pred_sy = max(0, y + vt_y0)
    sx0 = max(0, pred_sx - search)
    sy0 = max(0, pred_sy - search)
    sx1 = min(W, pred_sx + sw + search)
    sy1 = min(H, pred_sy + sh + search)
    roi = frame_gray[sy0:sy1, sx0:sx1]
    if roi.shape[0] < sh or roi.shape[1] < sw:
        return 0.0, x, y

    res = cv2.matchTemplate(roi, sub_template, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    # loc gives top-left of sub_template within roi.
    abs_x = sx0 + loc[0] - vt_x0
    abs_y = sy0 + loc[1] - vt_y0
    return float(score), int(abs_x), int(abs_y)


# ----------------------------- pass 2: propagation ----------------------------


def _propagate_step(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    x: float,
    y: float,
    template_gray: np.ndarray,
    W: int,
    H: int,
    phase_min: float,
    partial_min: float,
    partial_search: int,
    mostly_offscreen_frac: float,
) -> Optional[tuple[float, float]]:
    """One propagation step. Returns (new_x, new_y) or None if propagation should stop.

    The validate-every-step design: phase correlation predicts; partial template match
    validates. Drift from UI-chrome contamination produces high-response-but-wrong shifts
    that the previous (fallback-only) logic accepted — this catches them.
    """
    th, tw = template_gray.shape
    dx, dy, resp = estimate_translation(prev_gray, curr_gray, x, y, tw, th)
    nx_phase, ny_phase = x + dx, y + dy

    # Always validate. Search around the phase-corr prediction.
    score, mx, my = partial_match_score(
        curr_gray,
        template_gray,
        int(round(nx_phase)),
        int(round(ny_phase)),
        search=partial_search,
    )

    if score >= partial_min:
        # Partial match agrees — snap to it. Self-corrects accumulated drift.
        return float(mx), float(my)

    # Partial match disagrees. If the chunk should still be substantially visible,
    # the disagreement means we've drifted: stop.
    vfrac = visible_fraction(nx_phase, ny_phase, tw, th, W, H)
    if vfrac >= mostly_offscreen_frac:
        return None

    # Chunk is mostly off-screen: partial-template match is unreliable on a tiny sliver.
    # Trust phase correlation only if its response is genuinely strong.
    if resp >= phase_min:
        return nx_phase, ny_phase
    return None


def propagate_forward(
    cap: cv2.VideoCapture,
    anchor: Anchor,
    template_gray: np.ndarray,
    W: int,
    H: int,
    n_frames: int,
    positions: dict[int, Position],
    phase_min: float,
    partial_min: float,
    partial_search: int,
    mostly_offscreen_frac: float,
    min_visible_frac: float,
) -> list[tuple[int, float, float]]:
    th, tw = template_gray.shape
    cap.set(cv2.CAP_PROP_POS_FRAMES, anchor.frame_idx)
    ret, frame = cap.read()
    if not ret:
        return []
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x, y = float(anchor.x), float(anchor.y)
    results: list[tuple[int, float, float]] = []
    fidx = anchor.frame_idx + 1
    while fidx < n_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        existing = positions.get(fidx)
        if existing is not None and existing.source == "anchor":
            break

        step = _propagate_step(
            prev_gray, gray, x, y, template_gray, W, H,
            phase_min, partial_min, partial_search, mostly_offscreen_frac,
        )
        if step is None:
            break
        nx, ny = step
        if not is_visible(nx, ny, tw, th, W, H, min_visible_frac):
            break
        results.append((fidx, nx, ny))
        x, y = nx, ny
        prev_gray = gray
        fidx += 1
    return results


def propagate_backward(
    cap: cv2.VideoCapture,
    anchor: Anchor,
    template_gray: np.ndarray,
    W: int,
    H: int,
    back_buffer: int,
    positions: dict[int, Position],
    phase_min: float,
    partial_min: float,
    partial_search: int,
    mostly_offscreen_frac: float,
    min_visible_frac: float,
) -> list[tuple[int, float, float]]:
    th, tw = template_gray.shape
    start = max(0, anchor.frame_idx - back_buffer)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    grays: list[tuple[int, np.ndarray]] = []
    fidx = start
    while fidx <= anchor.frame_idx:
        ret, frame = cap.read()
        if not ret:
            break
        grays.append((fidx, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        fidx += 1
    if not grays:
        return []
    x, y = float(anchor.x), float(anchor.y)
    results: list[tuple[int, float, float]] = []
    for i in range(len(grays) - 1, 0, -1):
        _, curr_gray = grays[i]
        prev_idx, prev_gray = grays[i - 1]
        # Step from curr → prev: pass curr as the "prev" frame and prev as the "curr"
        # to _propagate_step, because the helper treats arg2 as the destination frame.
        step = _propagate_step(
            curr_gray, prev_gray, x, y, template_gray, W, H,
            phase_min, partial_min, partial_search, mostly_offscreen_frac,
        )
        if step is None:
            break
        nx, ny = step
        if not is_visible(nx, ny, tw, th, W, H, min_visible_frac):
            break
        existing = positions.get(prev_idx)
        if existing is not None and existing.source == "anchor":
            break
        results.append((prev_idx, nx, ny))
        x, y = nx, ny
    return results


# ----------------------------- smoothing --------------------------------------


def smooth_positions(
    positions: dict[int, Position], alpha: float
) -> dict[int, Position]:
    """EMA over time, forward and backward, then averaged. Anchors are left untouched."""
    if not positions:
        return positions
    idxs = sorted(positions.keys())

    fwd: dict[int, tuple[float, float]] = {}
    prev: Optional[tuple[float, float]] = None
    for f in idxs:
        p = positions[f]
        if p.source == "anchor" or p.source == "anchor_gap" or prev is None:
            fwd[f] = (p.x, p.y)
            prev = (p.x, p.y)
        else:
            sx = alpha * p.x + (1 - alpha) * prev[0]
            sy = alpha * p.y + (1 - alpha) * prev[1]
            fwd[f] = (sx, sy)
            prev = (sx, sy)

    bwd: dict[int, tuple[float, float]] = {}
    prev = None
    for f in reversed(idxs):
        p = positions[f]
        if p.source == "anchor" or p.source == "anchor_gap" or prev is None:
            bwd[f] = (p.x, p.y)
            prev = (p.x, p.y)
        else:
            sx = alpha * p.x + (1 - alpha) * prev[0]
            sy = alpha * p.y + (1 - alpha) * prev[1]
            bwd[f] = (sx, sy)
            prev = (sx, sy)

    out: dict[int, Position] = {}
    for f in idxs:
        p = positions[f]
        if p.source == "anchor" or p.source == "anchor_gap":
            out[f] = p
        else:
            fx, fy = fwd[f]
            bx, by = bwd[f]
            out[f] = Position(x=(fx + bx) / 2, y=(fy + by) / 2, source=p.source)
    return out


# ----------------------------- blurring ---------------------------------------


def apply_pixelate(
    frame: np.ndarray, region: tuple[int, int, int, int], block: int
) -> None:
    x, y, w, h = region
    roi = frame[y : y + h, x : x + w]
    if roi.size == 0:
        return
    nw = max(1, w // block)
    nh = max(1, h // block)
    small = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    frame[y : y + h, x : x + w] = pixelated


def apply_gaussian(
    frame: np.ndarray, region: tuple[int, int, int, int], ksize: int
) -> None:
    x, y, w, h = region
    roi = frame[y : y + h, x : x + w]
    if roi.size == 0:
        return
    k = ksize if ksize % 2 == 1 else ksize + 1
    blurred = cv2.GaussianBlur(roi, (k, k), 0)
    frame[y : y + h, x : x + w] = blurred


# ----------------------------- pass 3: write video ----------------------------


def write_blurred_video(
    video_path: str,
    silent_out_path: str,
    chunks: list[Chunk],
    args: argparse.Namespace,
    n_frames: int,
    fps: float,
    W: int,
    H: int,
    debug_dir: Optional[Path],
) -> dict[str, int]:
    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(silent_out_path, fourcc, fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Could not open VideoWriter for {silent_out_path}")

    blurred_counts: dict[str, int] = {c.name: 0 for c in chunks}
    report_every = max(1, n_frames // 50)
    score_lookups = {c.name: {s[0]: s[1] for s in c.all_scores} for c in chunks}
    chunk_colors = [
        (0, 255, 0), (0, 200, 255), (255, 100, 200), (255, 200, 0),
        (200, 0, 255), (0, 255, 255), (255, 0, 100), (100, 255, 100),
    ]

    fidx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        debug_overlays: list[tuple[int, tuple[int, int, int, int], tuple[int, int, int], str]] = []
        for ci, c in enumerate(chunks):
            pos = c.positions.get(fidx)
            if pos is None:
                continue
            region = clip_to_frame(pos.x, pos.y, c.tw, c.th, W, H, args.padding)
            if region is None:
                continue
            if args.method == "pixelate":
                apply_pixelate(frame, region, args.block_size)
            else:
                apply_gaussian(frame, region, args.blur_strength)
            blurred_counts[c.name] += 1
            if debug_dir is not None:
                score = score_lookups[c.name].get(fidx, float("nan"))
                label = f"{c.name} src={pos.source} score={score:.3f}"
                debug_overlays.append(
                    (ci, region, chunk_colors[ci % len(chunk_colors)], label)
                )

        if (
            debug_dir is not None
            and debug_overlays
            and fidx % max(1, args.debug_sample_stride) == 0
        ):
            dbg = frame.copy()
            for i, (_, region, color, label) in enumerate(debug_overlays):
                x, y, w, h = region
                cv2.rectangle(dbg, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    dbg,
                    label,
                    (10, 30 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            cv2.putText(
                dbg,
                f"f{fidx}",
                (10, 30 + len(debug_overlays) * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(debug_dir / f"frame_{fidx:06d}.png"), dbg)

        writer.write(frame)
        fidx += 1
        if fidx % report_every == 0:
            print(f"  Pass 3: {fidx}/{n_frames} frames written", flush=True)

    cap.release()
    writer.release()
    return blurred_counts


# ----------------------------- audio mux --------------------------------------


def mux_audio(original_path: str, silent_video_path: str, final_out_path: str) -> bool:
    if not shutil.which("ffmpeg"):
        print(
            "  ffmpeg not found on PATH; output will have no audio.",
            file=sys.stderr,
        )
        shutil.move(silent_video_path, final_out_path)
        return False

    # Probe whether the original has an audio stream.
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            original_path,
        ],
        capture_output=True,
        text=True,
    )
    has_audio = probe.returncode == 0 and "audio" in probe.stdout

    if not has_audio:
        shutil.move(silent_video_path, final_out_path)
        return True

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        silent_video_path,
        "-i",
        original_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        final_out_path,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(
            f"  ffmpeg mux failed: {r.stderr.strip()}\n  Falling back to silent output.",
            file=sys.stderr,
        )
        shutil.move(silent_video_path, final_out_path)
        return False
    try:
        os.remove(silent_video_path)
    except OSError:
        pass
    return True


# ----------------------------- main -------------------------------------------


def process_chunk_pass2(
    chunk: Chunk,
    video_path: str,
    n_frames: int,
    W: int,
    H: int,
    args: argparse.Namespace,
) -> None:
    """For one chunk: form clusters, fill anchor positions, run propagation, smooth."""
    chunk.clusters = form_clusters(
        chunk.anchors, gap_tol=args.gap_tol, min_size=args.min_cluster
    )
    print(
        f"  [{chunk.name}] Trusted clusters (>= {args.min_cluster} anchors, "
        f"gap-tol {args.gap_tol}): {len(chunk.clusters)}"
    )
    for i, c in enumerate(chunk.clusters):
        print(
            f"    cluster {i}: frames {c[0].frame_idx}..{c[-1].frame_idx} "
            f"({len(c)} anchors, top score {max(a.score for a in c):.3f})"
        )
    if not chunk.clusters:
        print(f"  [{chunk.name}] no trusted clusters; this chunk contributes no blur.")
        return

    # Phase A+B: anchor positions and in-cluster interpolation.
    for c in chunk.clusters:
        for a in c:
            chunk.positions[a.frame_idx] = Position(
                x=float(a.x), y=float(a.y), source="anchor"
            )
        for i in range(len(c) - 1):
            a1, a2 = c[i], c[i + 1]
            if a2.frame_idx - a1.frame_idx > 1:
                span = a2.frame_idx - a1.frame_idx
                for f in range(a1.frame_idx + 1, a2.frame_idx):
                    t = (f - a1.frame_idx) / span
                    chunk.positions[f] = Position(
                        x=a1.x * (1 - t) + a2.x * t,
                        y=a1.y * (1 - t) + a2.y * t,
                        source="anchor_gap",
                    )

    # Phase C: forward propagation.
    cap = cv2.VideoCapture(video_path)
    fwd_total = 0
    for c in chunk.clusters:
        results = propagate_forward(
            cap, c[-1], chunk.template_gray, W, H, n_frames, chunk.positions,
            args.phase_conf_min, args.partial_match_min, args.partial_search,
            args.mostly_offscreen_frac, args.min_visible_frac,
        )
        for f, x, y in results:
            if f not in chunk.positions:
                chunk.positions[f] = Position(x=x, y=y, source="prop_fwd")
                fwd_total += 1
    cap.release()

    # Phase D: backward propagation.
    cap = cv2.VideoCapture(video_path)
    bwd_total = 0
    for c in chunk.clusters:
        results = propagate_backward(
            cap, c[0], chunk.template_gray, W, H, args.back_buffer, chunk.positions,
            args.phase_conf_min, args.partial_match_min, args.partial_search,
            args.mostly_offscreen_frac, args.min_visible_frac,
        )
        for f, x, y in results:
            if f not in chunk.positions:
                chunk.positions[f] = Position(x=x, y=y, source="prop_back")
                bwd_total += 1
    cap.release()

    gap_total = sum(
        1 for p in chunk.positions.values() if p.source == "anchor_gap"
    )
    print(
        f"  [{chunk.name}] propagation: {fwd_total} fwd, {bwd_total} bwd, "
        f"{gap_total} in-cluster gaps"
    )

    chunk.positions = smooth_positions(chunk.positions, alpha=args.smooth_alpha)


def write_debug_csv(chunk: Chunk, debug_dir: Path) -> None:
    csv_path = debug_dir / f"per_frame_{chunk.name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame_idx", "match_score", "match_x", "match_y",
                "blur_source", "blur_x", "blur_y",
            ]
        )
        for fidx, score, mx, my in chunk.all_scores:
            pos = chunk.positions.get(fidx)
            if pos is None:
                w.writerow([fidx, f"{score:.4f}", mx, my, "", "", ""])
            else:
                w.writerow(
                    [
                        fidx, f"{score:.4f}", mx, my,
                        pos.source, f"{pos.x:.2f}", f"{pos.y:.2f}",
                    ]
                )


def main() -> int:
    args = parse_args()
    args = prompt_for_missing(args)

    if not os.path.isfile(args.video):
        print(f"Input video not found: {args.video}", file=sys.stderr)
        return 1

    crop_paths = args.crop if isinstance(args.crop, list) else [args.crop]
    for p in crop_paths:
        if not os.path.isfile(p):
            print(f"Sample crop not found: {p}", file=sys.stderr)
            return 1

    debug_dir: Optional[Path] = None
    if args.debug_dir:
        debug_dir = Path(args.debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

    # Build chunks, deduplicating names if two crops share a stem.
    seen_names: dict[str, int] = {}
    chunks: list[Chunk] = []
    for p in crop_paths:
        template_bgr = cv2.imread(p, cv2.IMREAD_COLOR)
        if template_bgr is None:
            print(f"Could not read crop image: {p}", file=sys.stderr)
            return 1
        template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
        base = Path(p).stem
        n = seen_names.get(base, 0)
        seen_names[base] = n + 1
        name = base if n == 0 else f"{base}_{n + 1}"
        chunks.append(Chunk(name=name, template_gray=template_gray))

    print(
        f"Pass 1: scanning every frame for high-confidence anchors "
        f"across {len(chunks)} chunk(s)..."
    )
    n_frames, W, H, fps = scan_anchors_multi(args.video, chunks, args.threshold)
    for c in chunks:
        scores = np.array([s[1] for s in c.all_scores]) if c.all_scores else None
        print(
            f"  [{c.name}] candidate anchors (>= {args.threshold}): "
            f"{len(c.anchors)} / {n_frames} frames"
        )
        if scores is not None and len(scores):
            print(
                f"    score stats: min={scores.min():.3f} max={scores.max():.3f} "
                f"mean={scores.mean():.3f} 95th={np.percentile(scores, 95):.3f}"
            )

    print("Pass 2: clustering and propagating per chunk...")
    for c in chunks:
        process_chunk_pass2(c, args.video, n_frames, W, H, args)

    print("Pass 3: writing blurred video (silent intermediate)...")
    final_out = args.output
    with tempfile.TemporaryDirectory() as tmp:
        silent = os.path.join(tmp, "silent_" + os.path.basename(final_out))
        if not silent.lower().endswith(".mp4"):
            silent = os.path.splitext(silent)[0] + ".mp4"
        blurred_counts = write_blurred_video(
            args.video, silent, chunks, args, n_frames, fps, W, H, debug_dir,
        )
        for c in chunks:
            print(f"  [{c.name}] blur applied to {blurred_counts[c.name]} frames.")

        print("Muxing audio from the original...")
        mux_audio(args.video, silent, final_out)

    if debug_dir is not None:
        for c in chunks:
            write_debug_csv(c, debug_dir)
        print(f"  Debug CSVs and annotated frames written to: {debug_dir}")

    print(f"\nDone. Output: {final_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
