#!/usr/bin/env python3
"""USB overrun must not feed leftover `_raw` samples into the IQ stream."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpvscan.sdr.bladerf import META_STATUS_OVERRUN, valid_rx_samples


def test_overrun_keeps_only_actual_count():
    n = valid_rx_samples(175_000, True, META_STATUS_OVERRUN, 1024)
    assert n == 1024


def test_overrun_actual_count_clamped_to_request():
    n = valid_rx_samples(512, True, META_STATUS_OVERRUN, 4096)
    assert n == 512


def test_overrun_empty_prefix_is_zero():
    assert valid_rx_samples(175_000, True, META_STATUS_OVERRUN, 0) == 0
    assert valid_rx_samples(175_000, True, META_STATUS_OVERRUN, -1) == 0


def test_success_without_overrun_keeps_full_request():
    assert valid_rx_samples(4096, True, 0, 0) == 4096
    assert valid_rx_samples(4096, True, 0, 128) == 4096


def test_non_meta_path_ignores_status():
    # Without SC16_Q11_META, actual_count is unused; success means n samples.
    assert valid_rx_samples(8192, False, META_STATUS_OVERRUN, 1) == 8192


def test_reused_raw_tail_is_not_converted():
    """Previous sync_rx leftovers sit past actual_count; they must not become IQ."""
    n = 8
    raw = np.arange(2 * n, dtype=np.int16)          # stale fill 0..15
    raw[:6] = np.array([100, 101, 200, 201, 300, 301], dtype=np.int16)
    n_valid = valid_rx_samples(n, True, META_STATUS_OVERRUN, 3)
    sliced = raw[: 2 * n_valid]
    assert sliced.tolist() == [100, 101, 200, 201, 300, 301]
    iq = sliced.astype(np.float32).view(np.complex64)
    assert len(iq) == 3


if __name__ == "__main__":
    test_overrun_keeps_only_actual_count()
    test_overrun_actual_count_clamped_to_request()
    test_overrun_empty_prefix_is_zero()
    test_success_without_overrun_keeps_full_request()
    test_non_meta_path_ignores_status()
    test_reused_raw_tail_is_not_converted()
    print("OK")
