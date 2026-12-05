"""Sweep later hop must not tear down a LOCK USB producer it never owned."""
from __future__ import annotations

from fpvscan.iqbuffer import IQRingBuffer
from tests.helpers import MockSource, make_engine


_threads: list = []


class _CapturingThread:
    """Records constructor kwargs; start() must not run USB."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self.target = target
        self.args = args
        self.kwargs = kwargs or {}
        self.daemon = daemon
        self.started = 0
        self.join_calls: list = []
        _threads.append(self)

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


def test_do_sweep_later_hop_does_not_stop_reader(monkeypatch):
    """#101 / #119 start dump *is* `retune_and_read` then a USB
    producer into the LOCK ring; `_start_reader` itself *does*
    `_stop_reader` before that dump. Sweep command *does*
    `_stop_reader`. Sweep hops via `_grab` / settled
    `retune_and_read`, not a LOCK ring teardown. #128 later hop
    already pins no `set_sample_rate` / `set_center_freq`.
    #129 later hop already pins no `set_gain` /
    `set_bias_tee`. #131 later hop already pins no `src.read`.
    #132 later hop already pins no `_start_reader`. The missing
    half: a later sweep hop must not `_stop_reader`. A leftover
    `self._stop_reader()` (copy-paste from `_start_reader` /
    Sweep command) at the top of the hop loop joins an orphan
    still in `sync_rx` (join timeout=2) or wipes a live ring
    that the hop never owned — `_grab` then races that join,
    or `_ring is None` while the pass still looks primed
    (`retune_calls` grew, spectrum events fired). Direct
    `_do_sweep` on a two-point 5.8 GHz plan + leftover LO at
    1.28 GHz + leftover frozen producer / ring; occupancy /
    decode stay out (zeros, no inspect). Freeze the IQ thread.
    Wrap `_stop_reader` so leftover-instead-of-grab cannot hang
    the pass. Src fs matches `scan.sample_rate` so the 1 Hz
    restart does not fire. File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    _threads.clear()
    fs = 20e6
    src = _Src(fs=fs)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    src.opened = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    plan = _two_hop_plan(eng)
    assert plan == [5810e6, 5818e6]
    need = int(eng.cfg["scan"]["fft_size"]) * int(eng.cfg["scan"]["averages"])
    leftover = _CapturingThread()
    leftover_ring = IQRingBuffer(capacity=4096)
    leftover_stop = eng._reader_stop
    eng._reader_thread = leftover
    eng._ring = leftover_ring
    _threads.clear()
    stop_calls = []
    orig_stop = eng._stop_reader

    def _stop(*a, **k):
        stop_calls.append((a, k))
        eng._stop.set()
        return orig_stop(*a, **k)

    eng._stop_reader = _stop
    try:
        eng.state.mode = "SWEEP"
        eng._do_sweep()
        assert eng._sweep_i == 2
        assert src.retune_calls == 2
        assert src.retune_hz == [5810e6, 5818e6]
        assert src.retune_n == [need, need]
        assert stop_calls == []
        assert leftover.join_calls == []
        assert not leftover_stop.is_set()
        assert eng._reader_thread is leftover
        assert eng._ring is leftover_ring
        assert _threads == []
        assert src.read_calls == 0
        assert src.read_n == []
        assert src.set_gain_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_bias_tee_calls == 0
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.set_center_freq_calls == 0
        assert src.open_calls == 0
        assert src.close_calls == 0
        assert src.opened is True
        assert src._fc == 5818e6
        assert eng._lock_tuned is None
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
    finally:
        eng._stop_reader = orig_stop
        eng._stop_reader()
        assert stop_calls == []
        assert leftover.join_calls == [2]
        assert _threads == []
        assert src.retune_calls == 2
        assert src._fc == 5818e6
