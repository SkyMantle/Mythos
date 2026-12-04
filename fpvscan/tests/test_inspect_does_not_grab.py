"""INSPECT dump must not skip settle_us via the sweep fast path."""
from __future__ import annotations

import numpy as np

from fpvscan.dsp.spectrum import Occupancy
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
        self.fast_calls = 0
        self.fast_hz: list[float] = []
        self.fast_n: list[int] = []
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

    def retune_and_read_fast(self, hz: float, n: int):
        """BladeRF primed-board path: ~20 µs skip, not settle_us."""
        self.fast_calls += 1
        self.fast_hz.append(float(hz))
        self.fast_n.append(int(n))
        self._fc = float(hz)
        return self._iq(n)


def test_inspect_does_not_grab(monkeypatch):
    """`_do_sweep` hops via `_grab`, which prefers
    `src.retune_and_read_fast` when the board has quick-tune
    profiles. #101 / #119 start dump *is* settled
    `retune_and_read`. #129 inspect already pins no
    `set_sample_rate` / `set_center_freq`. #131 inspect already
    pins no `src.read`. The missing half: `_inspect` must not
    `_grab`. Inspect dumps via settled `retune_and_read` at
    `occ.center_hz` for `inspect_ms` (BladeRF `settle_us`,
    typically 400 µs). A leftover `self._grab(occ.center_hz,
    int(fs * insp_s))` (copy-paste from the sweep hop) takes
    `retune_and_read_fast` on a primed board and skips the
    settle dump (~20 µs vs 400 µs) — classify scores unsettled
    IQ, or the fast `sync_rx` races a PLL that never waited
    (`retune_calls` still grew if both fire, or stayed 0 if
    grab replaced retune). Direct `_inspect` + leftover LO at
    1.28 GHz; zeros so classify stays out (no peek / LOCK).
    Source exposes `retune_and_read_fast` so leftover `_grab`
    cannot hide behind the settled fallback. Freeze the IQ
    thread. Wrap `_grab` so leftover-instead-of-settled cannot
    hang inspect. Src fs matches `scan.sample_rate` so the 1 Hz
    restart does not fire. File pacing (#102) is not pinned.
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
    occ = Occupancy(
        center_hz=5805e6, bandwidth_hz=8e6, peak_db=-20.0, snr_db=12.0)
    need = int(fs * (insp_ms / 1000.0))
    grab_calls = []
    orig_grab = eng._grab

    def _grab(f, n):
        grab_calls.append((float(f), int(n)))
        eng._stop.set()
        return orig_grab(f, n)

    eng._grab = _grab
    try:
        eng.state.mode = "SWEEP"
        eng._inspect(np.zeros(0, dtype=np.complex64), 5810e6, fs, occ)
        assert src.retune_calls == 1
        assert src.retune_hz == [5805e6]
        assert src.retune_n == [need]
        assert grab_calls == []
        assert src.fast_calls == 0
        assert src.fast_hz == []
        assert src.fast_n == []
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
        assert eng._reader_thread is None
        assert eng._ring is None
        assert eng._lock_tuned is None
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
    finally:
        eng._stop_reader()
        assert grab_calls == []
        assert src.fast_calls == 0
        assert src.retune_calls == 1
        assert src._fc == 5805e6
