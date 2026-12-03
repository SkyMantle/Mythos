"""INSPECT dump must not rewrite VGA gain while the LNA is on."""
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
        self.set_gain_db: list[float] = []
        self.set_bias_tee_calls = 0
        self.set_center_freq_calls = 0
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []
        self.set_sample_rate_hz: list[float] = []
        self.read_calls = 0

    def set_gain(self, db):
        self.set_gain_calls += 1
        self.set_gain_db.append(float(db))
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
        return super().read(n)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def test_inspect_does_not_set_gain(monkeypatch):
    """#50 `_run` *does* `set_gain(gain_db)` then `_apply_bias_tee_gain`
    after open (helpers omit `sdr.bias_tee` so default False → YAML
    30, then the leftover compensated 15 is the live VGA while LNA
    is on). The `bias_tee` command *does* both on a click. #121
    later LOCK field / #123 ring-None restart / #128 `_run`
    `finally` / #129 later sweep hop do not `set_gain`. #129
    inspect already pins no `set_sample_rate` / `set_center_freq`.
    The missing half: `_inspect` must not `src.set_gain`. Inspect
    dump is settled `retune_and_read` at `occ.center_hz` for
    `inspect_ms`, not a radio-knob rewrite. A leftover
    `self.src.set_gain(self.cfg["sdr"]["gain_db"])` or
    `_apply_bias_tee_gain(False)` (copy-paste from `_run` after
    open) at the top of `_inspect` rewrites compensated 15 → 30
    while the LNA is still on — ADC clips, CVBS bars, or races
    live `sync_rx` (#27 ERR_IO / NIOS). Inspect still looks
    primed (`retune_calls` grew). Direct `_inspect` with leftover
    compensated VGA / tee ON; zeros so classify stays out (no
    peek / LOCK). Freeze the IQ thread. Wrap `set_gain` so a
    leftover rewrite cannot hang inspect. Src fs matches
    `scan.sample_rate` so the 1 Hz restart does not fire. File
    pacing (#102) is not pinned.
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
    orig_sg = src.set_gain

    def _sg(db):
        eng._stop.set()
        return orig_sg(db)

    src.set_gain = _sg
    try:
        eng.state.mode = "SWEEP"
        eng._inspect(np.zeros(0, dtype=np.complex64), 5810e6, fs, occ)
        assert src.retune_calls == 1
        assert src.retune_hz == [5805e6]
        assert src.retune_n == [need]
        assert src.set_gain_calls == 0
        assert src.set_gain_db == []
        assert src.gain == 15.0
        assert src.gain != 30.0
        assert src.bias is True
        assert src.set_bias_tee_calls == 0
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.set_center_freq_calls == 0
        assert src._fc == 5805e6
        assert src.center_freq == 5805e6
        assert src.read_calls == 0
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
        assert src.set_gain_calls == 0
        assert src.gain == 15.0
