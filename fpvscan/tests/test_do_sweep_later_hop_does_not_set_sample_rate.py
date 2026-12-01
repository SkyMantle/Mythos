"""Sweep later hop must not rewrite the sample clock when fs already matches."""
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
        self.set_sample_rate_hz: list[float] = []
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []
        self.set_center_freq_calls = 0

    def set_sample_rate(self, hz):
        self.set_sample_rate_hz.append(float(hz))
        super().set_sample_rate(hz)

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        super().set_center_freq(hz)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def _two_hop_plan(eng) -> list[float]:
    """Two 5.8 GHz hops so a later hop is in the same `_do_sweep` call.

    Auto-step at 20 Msps / 20 MHz channel is 8 MHz; start+fs/2 then
    +step, with stop just after the second point.
    """
    scan = eng.cfg["scan"]
    scan["start_hz"] = 5800e6
    scan["stop_hz"] = 5826e6
    scan["priority_bands"] = False
    scan["fft_size"] = 256
    scan["averages"] = 1
    scan["auto_peek"] = False
    return eng._sweep_plan()


def test_do_sweep_later_hop_does_not_set_sample_rate(monkeypatch):
    """#2 / `_do_lock` *does* `set_sample_rate(fs_want)` when
    `abs(src.sample_rate - fs_want) > 1` (the 1 Hz gate). #50
    `_run` *does* `set_sample_rate` once after open. #116
    `_start_reader` does not `set_sample_rate`. #126 later LOCK
    field does not rewrite fs when it already matches. `_do_sweep`
    *does* the same 1 Hz gate at the top of the pass. The missing
    half: a later hop of that pass must not `src.set_sample_rate`
    when fs already matches. Sweep hops via `_grab` / settled
    `retune_and_read`, not a leftover `_config_stream` restart.
    A leftover `self.src.set_sample_rate(fs)` (copy-paste from
    `_run` / the >1 Hz branch) at the top of `_do_sweep` or
    inside the hop loop restarts the bladeRF RX stream on every
    hop while fs already matches — PLL dump races `sync_rx`
    (#27 ERR_IO / NIOS), the pass still looks primed
    (`retune_calls` grew, spectrum events fired). Direct
    `_do_sweep` on a two-point 5.8 GHz plan; occupancy / decode
    stay out (zeros, no inspect). Freeze the IQ thread. Wrap
    `set_sample_rate` so a leftover restart cannot hang the
    pass. Src fs matches `scan.sample_rate` so the 1 Hz restart
    does not fire. File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    plan = _two_hop_plan(eng)
    assert plan == [5810e6, 5818e6]
    need = int(eng.cfg["scan"]["fft_size"]) * int(eng.cfg["scan"]["averages"])
    orig_ssr = src.set_sample_rate

    def _ssr(hz):
        eng._stop.set()
        return orig_ssr(hz)

    src.set_sample_rate = _ssr
    try:
        eng.state.mode = "SWEEP"
        eng._do_sweep()
        assert eng._sweep_i == 2
        assert src.retune_calls == 2
        assert src.retune_hz == [5810e6, 5818e6]
        assert src.retune_n == [need, need]
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.set_center_freq_calls == 0
        assert src._fc == 5818e6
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
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == fs
