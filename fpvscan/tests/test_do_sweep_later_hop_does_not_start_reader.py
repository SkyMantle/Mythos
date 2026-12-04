"""Sweep later hop must not start the LOCK USB producer."""
from __future__ import annotations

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


def test_do_sweep_later_hop_does_not_start_reader(monkeypatch):
    """#101 / #119 start dump *is* `retune_and_read` then a USB
    producer into the LOCK ring. Sweep hops via `_grab` /
    settled `retune_and_read`, not a LOCK ring. #128 later hop
    already pins no `set_sample_rate` / `set_center_freq`.
    #129 later hop already pins no `set_gain` /
    `set_bias_tee`. #131 later hop already pins no `src.read`.
    The missing half: a later sweep hop must not
    `_start_reader`. A leftover `self._start_reader(f, fs,
    ring_seconds)` (copy-paste from `_do_lock`) at the top of
    the hop loop starts a live `sync_rx` producer racing the
    hop dump, or replaces `_grab` with a 10 ms start capture
    (`retune_calls` still grew if both fire, `_reader_thread`
    looks primed, spectrum events still fire). Direct
    `_do_sweep` on a two-point 5.8 GHz plan + leftover LO at
    1.28 GHz; occupancy / decode stay out (zeros, no inspect).
    Freeze the IQ thread. Wrap `_start_reader` so leftover-
    instead-of-grab cannot hang the pass. Src fs matches
    `scan.sample_rate` so the 1 Hz restart does not fire. File
    pacing (#102) is not pinned.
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
    start_calls = []
    orig_start = eng._start_reader

    def _start(*a, **k):
        start_calls.append((a, k))
        eng._stop.set()
        return orig_start(*a, **k)

    eng._start_reader = _start
    try:
        eng.state.mode = "SWEEP"
        eng._do_sweep()
        assert eng._sweep_i == 2
        assert src.retune_calls == 2
        assert src.retune_hz == [5810e6, 5818e6]
        assert src.retune_n == [need, need]
        assert start_calls == []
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
        assert eng._reader_thread is None
        assert eng._ring is None
        assert eng._lock_tuned is None
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
    finally:
        eng._stop_reader()
        assert start_calls == []
        assert _threads == []
        assert src.retune_calls == 2
        assert src._fc == 5818e6
