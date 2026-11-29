"""LOCK stop-reader must drop the ring without rewriting the sample clock."""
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

    def set_sample_rate(self, hz):
        self.set_sample_rate_hz.append(float(hz))
        super().set_sample_rate(hz)


def test_stop_reader_does_not_set_sample_rate(monkeypatch):
    """#2 / `_do_lock` *does* `set_sample_rate(fs_want)` when
    `abs(src.sample_rate - fs_want) > 1` (the 1 Hz gate). #50
    `_run` *does* `set_sample_rate` once after open. #116
    `_start_reader` does not `set_sample_rate`. #124 `_do_lock`
    after stop does not rewrite fs when it already matches.
    #121 stop does not `set_gain` / `set_bias_tee`. The
    missing half: `_stop_reader` itself must not
    `src.set_sample_rate`. Teardown is Event + join + null
    ring, not the clock owner. Sweep command / peek-expiry /
    the >1 Hz fs restart (#2) call stop, then the next
    `_grab` / `_start_reader` on the same handle. A leftover
    `self.src.set_sample_rate(self.cfg["video"]["sample_rate"])`
    (copy-paste from `_run` / the >1 Hz branch) during
    teardown restarts the bladeRF RX stream (`_config_stream`)
    while the orphan is still in `sync_rx` (#27 ERR_IO /
    NIOS), or hops the clock on every Sweep without the 1 Hz
    gate. The teardown still looks live (`thread is None`,
    ring is None). Direct `_stop_reader` after planting
    leftover fs at 10 MHz; occupancy / decode stay out.
    Freeze the IQ thread. Did not pin join timeout=2 (#10).
    File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=10e6)
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5)
    try:
        eng._start_reader(5800e6, fs, 0.5)
        leftover = eng._reader_thread
        dump = eng._ring
        ev = eng._reader_stop
        ten_ms = max(2048, int(fs * 0.01))
        assert leftover is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == 10e6
        assert src.retune_calls == 1
        assert eng._lock_tuned == 5800e6
        eng._stop_reader()
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == 10e6
        assert src.sample_rate != 20e6
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover.join_calls != []
        assert ev.is_set()
        assert src.retune_calls == 1
        assert src._fc == 5800e6
        assert eng._lock_tuned == 5800e6
    finally:
        eng._stop_reader()
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == 10e6
