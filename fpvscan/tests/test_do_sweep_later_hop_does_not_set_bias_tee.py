"""Sweep later hop must not drop the bias-tee rail."""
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
        self.set_gain_calls = 0
        self.set_bias_tee_calls = 0
        self.set_bias_tee_on: list[bool] = []
        self.set_center_freq_calls = 0
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []
        self.set_sample_rate_hz: list[float] = []

    def set_gain(self, db):
        self.set_gain_calls += 1
        super().set_gain(db)

    def set_bias_tee(self, on):
        self.set_bias_tee_calls += 1
        self.set_bias_tee_on.append(bool(on))
        return super().set_bias_tee(on)

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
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


def test_do_sweep_later_hop_does_not_set_bias_tee(monkeypatch):
    """#50 `_run` / the `bias_tee` command *do* `set_bias_tee` then
    `_apply_bias_tee_gain`. #27 toggling the tee during a live
    `sync_rx` is the USB race. #121 later LOCK field / #123
    ring-None restart / #128 `_run` `finally` do not
    `set_bias_tee`. #128 later hop already pins no
    `set_sample_rate` / `set_center_freq`. The missing half: a
    later sweep hop must not `src.set_bias_tee`. Sweep hop is
    `_grab` / settled `retune_and_read`, not a 4.5 V rail rewrite.
    A leftover `self.src.set_bias_tee(self.cfg["sdr"].get(
    "bias_tee", False))` (copy-paste from `_run`; helpers omit
    the key so default False) at the top of `_do_sweep` or
    inside the hop loop drops the LNA on every hop while VGA is
    still the compensated 15 dB — SNR collapses, or the rail
    races `sync_rx` (#27 ERR_IO / NIOS). A leftover
    `set_bias_tee(True)` raises 4.5 V on a hop the operator did
    not ask for. The pass still looks primed (`retune_calls`
    grew, spectrum events fired). Direct `_do_sweep` on a
    two-point 5.8 GHz plan + leftover tee ON; occupancy / decode
    stay out (zeros, no inspect). Freeze the IQ thread. Wrap
    `set_bias_tee` so a leftover rail rewrite cannot hang the
    pass. Src fs matches `scan.sample_rate` so the 1 Hz restart
    does not fire. File pacing (#102) is not pinned.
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
    orig_sbt = src.set_bias_tee

    def _sbt(on):
        eng._stop.set()
        return orig_sbt(on)

    src.set_bias_tee = _sbt
    try:
        eng.state.mode = "SWEEP"
        eng._do_sweep()
        assert eng._sweep_i == 2
        assert src.retune_calls == 2
        assert src.retune_hz == [5810e6, 5818e6]
        assert src.retune_n == [need, need]
        assert src.set_bias_tee_calls == 0
        assert src.set_bias_tee_on == []
        assert src.bias is True
        assert src.bias is not False
        assert src.gain == 15.0
        assert src.set_gain_calls == 0
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.set_center_freq_calls == 0
        assert src._fc == 5818e6
        assert eng._reader_thread is None
        assert eng._ring is None
        assert eng._lock_tuned is None
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
    finally:
        eng._stop_reader()
        assert src.set_bias_tee_calls == 0
        assert src.bias is True
