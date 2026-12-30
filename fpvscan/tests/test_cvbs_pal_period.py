#!/usr/bin/env python3
"""PAL at the shipped LOCK rate must seed DecodeState.

At 35 Msps with channel_bw 10 MHz the channelizer decimates by 3
(fs_ch = 11.667 Msps). PAL's 15 625 Hz line is then 746⅔ samples, so
inter-sync gaps are 746 or 747 and the 40th percentile equals the
mode (747). A strict `>` vs that percentile used to take the median
of an empty slice, return no frame, and leave LOCK without a picture.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpvscan.dsp import cvbs


LINE_PAL = 15625.0
LINE_NTSC = 15734.264
# Shipped config: video.sample_rate / video.channel_bw_hz → dec=3
FS_LOCK = 35e6 / 3


def _cvbs(fs: float, seconds: float = 0.08, line_rate: float = LINE_PAL,
          field_lines: int = 312) -> np.ndarray:
    n = int(fs * seconds)
    t = np.arange(n, dtype=np.float64) / fs
    lt = 1.0 / line_rate
    line = np.floor(t / lt).astype(np.int64)
    x = t - line * lt
    v = np.full(n, 0.30, dtype=np.float32)
    v[x < 4.7e-6] = 0.0
    field_line = line % field_lines
    in_act = (x >= 9.4e-6) & (x < lt - 1.5e-6)
    u = np.clip((x - 9.4e-6) / (lt - 10.9e-6), 0, 1)
    bars = (np.floor(u * 8) / 7.0).astype(np.float32)
    v[in_act] = (0.30 + 0.70 * bars)[in_act]
    vs = field_line < 3
    if np.any(vs):
        x2 = np.mod(x, lt / 2)
        broad = np.where(x2 < (lt / 2 - 4.7e-6), 0.0, 0.30).astype(np.float32)
        v[vs] = broad[vs]
    return v


def test_pal_decodes_at_shipped_lock_rate():
    """35 Msps / 10 MHz → 11.667 Msps: PAL line period is not an integer."""
    v = _cvbs(FS_LOCK, line_rate=LINE_PAL)
    frame = cvbs.decode(v, FS_LOCK, width=64)
    assert frame is not None, (
        "PAL at 35e6/3 must decode; empty median of line gaps used to "
        "return None and LOCK never showed a picture"
    )
    assert abs(frame.line_rate - LINE_PAL) < 50, frame.line_rate
    assert frame.lines >= 200, frame.lines


def test_pal_attempt_does_not_empty_median_at_746_two_thirds():
    v = _cvbs(FS_LOCK, line_rate=LINE_PAL)
    score, frame, t0 = cvbs._attempt(v, FS_LOCK, width=64, max_lines=288)
    assert score > 0.5, score
    assert frame is not None
    assert t0 is not None


def test_ntsc_still_decodes_at_same_rate():
    v = _cvbs(FS_LOCK, line_rate=LINE_NTSC, field_lines=262)
    frame = cvbs.decode(v, FS_LOCK, width=64)
    assert frame is not None
    assert abs(frame.line_rate - LINE_NTSC) < 50, frame.line_rate


def test_pal_integer_period_still_decodes():
    """35 Msps with dec=1: PAL period is exactly 2240 samples."""
    fs = 35e6
    v = _cvbs(fs, line_rate=LINE_PAL)
    frame = cvbs.decode(v, fs, width=64)
    assert frame is not None
    assert abs(frame.line_rate - LINE_PAL) < 50, frame.line_rate


if __name__ == "__main__":
    test_pal_decodes_at_shipped_lock_rate()
    test_pal_attempt_does_not_empty_median_at_746_two_thirds()
    test_ntsc_still_decodes_at_same_rate()
    test_pal_integer_period_still_decodes()
    print("OK")
