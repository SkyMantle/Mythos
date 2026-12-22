#!/usr/bin/env python3
"""Регресія: classify_video не повинен приймати одиночний пік як відео.

INSPECT шукає рядкову лінію 15.6/15.7 кГц у ЧМ-демодуляті. Сама лінія
недостатня — такий пік дає будь-яка вузька завада. Ознака розгортки —
гребінець 2-ї/3-ї гармонік. Перевірка `harm < 1` стояла після
безумовного `return`, тож шумний тон PAL-частоти проходив з
confidence 0.6 (поріг auto-peek) і свіп зривався на сніг.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpvscan.dsp import demod

LINE_PAL = demod.LINE_PAL
FS = 2_000_000.0
N = int(FS * 0.08)


def _t():
    return np.arange(N) / FS


def test_noisy_line_tone_without_harmonics_is_rejected():
    """Реалістична вузька завада: сильна лінія 15.625 кГц на шумі, без гребінця."""
    rng = np.random.default_rng(0)
    t = _t()
    base = (0.05 * rng.standard_normal(N)
            + np.sin(2 * np.pi * LINE_PAL * t)).astype(np.float32)
    s = demod.classify_video(base, FS)
    assert s.harmonics == 0, f"очікували 0 гармонік, є {s.harmonics}"
    assert not s.is_video, (
        f"одиночний пік прийнято як відео: {s.standard} conf={s.confidence} "
        f"prom={s.prominence_db}"
    )
    assert s.confidence == 0.0
    assert abs(s.line_rate - LINE_PAL) < 150.0


def test_line_rate_comb_is_accepted():
    """Імпульсна розгортка дає гребінець — це справжнє аналогове відео."""
    t = _t()
    comb = (np.sin(2 * np.pi * LINE_PAL * t)
            + 0.5 * np.sin(2 * np.pi * 2 * LINE_PAL * t)
            + 0.35 * np.sin(2 * np.pi * 3 * LINE_PAL * t)).astype(np.float32)
    s = demod.classify_video(comb, FS)
    assert s.harmonics >= 1, f"гребінець мав дати гармоніки, є {s.harmonics}"
    assert s.is_video, (
        f"гребінець рядкової відхилено: {s.standard} conf={s.confidence} "
        f"harm={s.harmonics} reason={s.reason!r}"
    )
    assert s.standard == "PAL"
    assert s.confidence >= 0.6


if __name__ == "__main__":
    test_noisy_line_tone_without_harmonics_is_rejected()
    test_line_rate_comb_is_accepted()
    print("OK")
