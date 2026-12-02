"""INSPECT dump must not hop the LO with a bare PLL write."""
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
        self.set_center_freq_calls = 0
        self.set_center_freq_hz: list[float] = []
        self.set_sample_rate_hz: list[float] = []
        self.set_gain_calls = 0
        self.set_bias_tee_calls = 0
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        self.set_center_freq_hz.append(float(hz))
        super().set_center_freq(hz)

    def set_sample_rate(self, hz):
        self.set_sample_rate_hz.append(float(hz))
        super().set_sample_rate(hz)

    def set_gain(self, db):
        self.set_gain_calls += 1
        super().set_gain(db)

    def set_bias_tee(self, on):
        self.set_bias_tee_calls += 1
        return super().set_bias_tee(on)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def test_inspect_does_not_set_center_freq(monkeypatch):
    """#101 / #119 `_start_reader` *does* hop via settled
    `retune_and_read` and does not `src.set_center_freq`.
    BladeRF `retune_and_read` *internally* `set_center_freq`
    then dumps `settle_us`; engine-level MockSource sets `_fc`
    inside retune without calling the setter. `_do_sweep` hops
    the same way: `_grab` → settled `retune_and_read`. #126
    later LOCK field / #128 later sweep hop do not
    `set_center_freq`. The missing half: `_inspect` must not
    `src.set_center_freq`. The LO owner is the inspect dump at
    `occ.center_hz`, not a leftover PLL write on every
    candidate. A leftover `self.src.set_center_freq(
    occ.center_hz)` (copy-paste from `BladeRF.retune_and_read`
    / a Sweep hop) at the top of `_inspect` hops the PLL
    without the settle dump — extra `bladerf_set_frequency`
    races `sync_rx` (#27 ERR_IO / NIOS) while inspect still
    looks primed (`retune_calls` grew, `_fc` moved). Direct
    `_inspect` + leftover LO at 1.28 GHz; zeros so classify
    stays out (no peek / LOCK). Freeze the IQ thread. Wrap
    `set_center_freq` so a leftover hop cannot hang inspect.
    Src fs matches `scan.sample_rate` so the 1 Hz restart does
    not fire. File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    insp_ms = 5.0
    src = _Src(fs=fs)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    eng.cfg["scan"]["inspect_ms"] = insp_ms
    eng.cfg["scan"]["auto_peek"] = False
    eng.cfg["scan"]["debug_candidates"] = False
    occ = Occupancy(
        center_hz=5805e6, bandwidth_hz=8e6, peak_db=-20.0, snr_db=12.0)
    need = int(fs * (insp_ms / 1000.0))
    orig_scf = src.set_center_freq

    def _scf(hz):
        eng._stop.set()
        return orig_scf(hz)

    src.set_center_freq = _scf
    try:
        eng.state.mode = "SWEEP"
        eng._inspect(np.zeros(0, dtype=np.complex64), 5810e6, fs, occ)
        assert src.retune_calls == 1
        assert src.retune_hz == [5805e6]
        assert src.retune_n == [need]
        assert src.set_center_freq_calls == 0
        assert src.set_center_freq_hz == []
        assert src._fc == 5805e6
        assert src.center_freq == 5805e6
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_gain_calls == 0
        assert src.set_bias_tee_calls == 0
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
        assert src.set_center_freq_calls == 0
