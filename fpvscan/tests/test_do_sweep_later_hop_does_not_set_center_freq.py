"""Sweep later hop must not hop the LO with a bare PLL write."""
from __future__ import annotations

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
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []
        self.set_sample_rate_hz: list[float] = []

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        self.set_center_freq_hz.append(float(hz))
        super().set_center_freq(hz)

    def set_sample_rate(self, hz):
        self.set_sample_rate_hz.append(float(hz))
        super().set_sample_rate(hz)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def _two_hop_plan(eng) -> list[float]:
    """Two 5.8 GHz hops so a later hop is in the same `_do_sweep` call."""
    scan = eng.cfg["scan"]
    scan["start_hz"] = 5800e6
    scan["stop_hz"] = 5826e6
    scan["priority_bands"] = False
    scan["fft_size"] = 256
    scan["averages"] = 1
    scan["auto_peek"] = False
    return eng._sweep_plan()


def test_do_sweep_later_hop_does_not_set_center_freq(monkeypatch):
    """#101 / #119 `_start_reader` *does* hop via settled
    `retune_and_read` and does not `src.set_center_freq`.
    BladeRF `retune_and_read` *internally* `set_center_freq`
    then dumps `settle_us`; engine-level MockSource sets `_fc`
    inside retune without calling the setter. `_do_sweep` hops
    the same way: `_grab` → settled `retune_and_read` (or
    `retune_and_read_fast`). #126 later LOCK field does not
    `set_center_freq`. The missing half: a later sweep hop must
    not `src.set_center_freq`. The LO owner is `_grab`'s settled
    dump, not a leftover PLL write on every hop. A leftover
    `self.src.set_center_freq(f)` (copy-paste from
    `BladeRF.retune_and_read` / a Sweep hop) inside the hop
    loop hops the PLL without the settle dump — extra
    `bladerf_set_frequency` races `sync_rx` (#27 ERR_IO /
    NIOS) while the pass still looks primed (`retune_calls`
    grew, spectrum events fired). Direct `_do_sweep` on a
    two-point 5.8 GHz plan + leftover LO at 1.28 GHz after the
    first hop; occupancy / decode stay out (zeros, no inspect).
    Freeze the IQ thread. Wrap `set_center_freq` so a leftover
    hop cannot hang the pass. Src fs matches `scan.sample_rate`
    so the 1 Hz restart does not fire. File pacing (#102) is
    not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    plan = _two_hop_plan(eng)
    assert plan == [5810e6, 5818e6]
    need = int(eng.cfg["scan"]["fft_size"]) * int(eng.cfg["scan"]["averages"])
    orig_retune = src.retune_and_read
    orig_scf = src.set_center_freq

    def _retune(hz, n):
        out = orig_retune(hz, n)
        if len(src.retune_hz) == 1:
            src._fc = 1280e6
        return out

    def _scf(hz):
        eng._stop.set()
        return orig_scf(hz)

    src.retune_and_read = _retune
    src.set_center_freq = _scf
    try:
        eng.state.mode = "SWEEP"
        eng._do_sweep()
        assert eng._sweep_i == 2
        assert src.retune_calls == 2
        assert src.retune_hz == [5810e6, 5818e6]
        assert src.retune_n == [need, need]
        assert src.set_center_freq_calls == 0
        assert src.set_center_freq_hz == []
        assert src._fc == 5818e6
        assert src.center_freq == 5818e6
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._reader_thread is None
        assert eng._ring is None
        assert eng._lock_tuned is None
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
    finally:
        eng._stop_reader()
        assert src.set_center_freq_calls == 0
