"""INSPECT dump must not tear down a LOCK USB producer it never owned."""
from __future__ import annotations

import numpy as np

from fpvscan.dsp.spectrum import Occupancy
from fpvscan.iqbuffer import IQRingBuffer
from tests.helpers import MockSource, make_engine


class _CapturingThread:
    """Records constructor kwargs; start() must not run USB."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self.target = target
        self.args = args
        self.kwargs = kwargs or {}
        self.daemon = daemon
        self.started = 0
        self.join_calls: list = []

    def start(self):
        self.started += 1

    def join(self, timeout=None):
        self.join_calls.append(timeout)


class _Src(MockSource):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.set_gain_calls = 0
        self.set_bias_tee_calls = 0
        self.set_center_freq_calls = 0
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []
        self.set_sample_rate_hz: list[float] = []
        self.read_calls = 0
        self.read_n: list[int] = []
        self.open_calls = 0
        self.close_calls = 0

    def open(self):
        self.open_calls += 1
        super().open()

    def close(self):
        self.close_calls += 1
        super().close()

    def set_gain(self, db):
        self.set_gain_calls += 1
        super().set_gain(db)

    def set_bias_tee(self, on):
        self.set_bias_tee_calls += 1
        return super().set_bias_tee(on)

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        super().set_center_freq(hz)

    def set_sample_rate(self, hz):
        self.set_sample_rate_hz.append(float(hz))
        super().set_sample_rate(hz)

    def read(self, n: int):
        self.read_calls += 1
        self.read_n.append(int(n))
        return super().read(n)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def test_inspect_does_not_stop_reader(monkeypatch):
    """#101 / #119 `_start_reader` dump *is* `retune_and_read`
    then a USB producer into the LOCK ring; `_start_reader`
    itself *does* `_stop_reader` before that dump. Sweep
    command *does* `_stop_reader`. #132 inspect already pins
    no `_start_reader`. Inspect dump is not a LOCK ring
    teardown: it must not `_stop_reader`. A leftover
    `self._stop_reader()` (copy-paste from `_start_reader` /
    Sweep command / `_run` finally) at the top of `_inspect`
    joins an orphan still in `sync_rx` (join timeout=2) or
    wipes a live ring that inspect never owned — classify
    then dumps via settled `retune_and_read` racing that
    join, or `_ring is None` while `_fc` still moved
    (`retune_calls` still grew). Direct `_inspect` + leftover
    LO at 1.28 GHz + leftover frozen producer / ring; zeros
    so classify stays out (no peek / LOCK). Freeze the IQ
    thread. Wrap `_stop_reader` so leftover-instead-of-dump
    cannot hang inspect. Src fs matches `scan.sample_rate`
    so the 1 Hz restart does not fire. File pacing (#102) is
    not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    insp_ms = 5.0
    src = _Src(fs=fs)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    src.opened = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    eng.cfg["scan"]["inspect_ms"] = insp_ms
    eng.cfg["scan"]["auto_peek"] = False
    eng.cfg["scan"]["debug_candidates"] = False
    leftover = _CapturingThread()
    leftover_ring = IQRingBuffer(capacity=4096)
    leftover_stop = eng._reader_stop
    eng._reader_thread = leftover
    eng._ring = leftover_ring
    occ = Occupancy(
        center_hz=5805e6, bandwidth_hz=8e6, peak_db=-20.0, snr_db=12.0)
    need = int(fs * (insp_ms / 1000.0))
    stop_calls = []
    orig_stop = eng._stop_reader

    def _stop(*a, **k):
        stop_calls.append((a, k))
        eng._stop.set()
        return orig_stop(*a, **k)

    eng._stop_reader = _stop
    try:
        eng.state.mode = "SWEEP"
        eng._inspect(np.zeros(0, dtype=np.complex64), 5810e6, fs, occ)
        assert src.retune_calls == 1
        assert src.retune_hz == [5805e6]
        assert src.retune_n == [need]
        assert stop_calls == []
        assert leftover.join_calls == []
        assert not leftover_stop.is_set()
        assert eng._reader_thread is leftover
        assert eng._ring is leftover_ring
        assert src.read_calls == 0
        assert src.read_n == []
        assert src._fc == 5805e6
        assert src.center_freq == 5805e6
        assert src.set_center_freq_calls == 0
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_gain_calls == 0
        assert src.set_bias_tee_calls == 0
        assert src.open_calls == 0
        assert src.close_calls == 0
        assert src.opened is True
        assert eng.state.mode == "SWEEP"
        assert eng.state.lock_target is None
        assert eng._lock_tuned is None
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
    finally:
        eng._stop_reader = orig_stop
        eng._stop_reader()
        assert stop_calls == []
        assert leftover.join_calls == [2]
        assert src.retune_calls == 1
        assert src._fc == 5805e6
