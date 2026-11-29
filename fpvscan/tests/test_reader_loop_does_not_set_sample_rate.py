"""LOCK USB reader must fill the ring without rewriting the sample clock."""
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


def test_reader_loop_does_not_set_sample_rate(monkeypatch):
    """#2 / `_do_lock` *does* `set_sample_rate(fs_want)` when
    `abs(src.sample_rate - fs_want) > 1` (the 1 Hz gate). #50
    `_run` *does* `set_sample_rate` once after open. #116
    `_start_reader` does not `set_sample_rate`. #108 / #110 /
    #114 the USB producer *does* `src.read` 5 ms chunks onto
    the dump. #123 the loop does not `set_gain` /
    `set_bias_tee`. #124 the loop does not `set_center_freq` /
    `retune_and_read`; those pin `set_sample_rate_calls == 0`
    only as a secondary assert. The missing half:
    `_reader_loop` itself must not `src.set_sample_rate`. The
    USB producer is not the clock owner. A leftover
    `self.src.set_sample_rate(fs)` (copy-paste from `_run` /
    the >1 Hz branch) at the top of the loop would pass #116
    (start never hits the loop) and #124 (those wrap `read` /
    `retune_and_read` without counting the setter as a hang
    path) and still restart the bladeRF RX stream
    (`_config_stream`) on every 5 ms chunk — PLL dump races
    the live `sync_rx` (#27 ERR_IO / NIOS), DecodeState
    reseeds, tracking never shrinks. The dump still looks
    primed (`retune_calls==1`, filled grew). Direct
    `_reader_loop` after `_start_reader` with leftover fs at
    10 MHz; occupancy / decode stay out. Freeze the IQ
    thread. Wrap both `read` and `set_sample_rate` so a
    leftover-instead-of-read cannot hang the loop. File
    pacing (#102) is not pinned.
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
        ten_ms = max(2048, int(fs * 0.01))
        five_ms = max(1024, int(fs * 0.005))
        assert leftover is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == 10e6
        assert src.retune_calls == 1
        ns: list[int] = []
        orig_read = src.read
        orig_set = src.set_sample_rate

        def _read(n):
            ns.append(int(n))
            eng._reader_stop.set()
            return orig_read(n)

        def _set_fs(hz):
            eng._reader_stop.set()
            return orig_set(hz)

        src.read = _read
        src.set_sample_rate = _set_fs
        eng._reader_loop(fs)
        assert ns == [five_ms]
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == 10e6
        assert src.sample_rate != 20e6
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._reader_err is None
        assert eng._ring is dump
        assert dump.filled == ten_ms + five_ms
        assert leftover.started == 1
        assert leftover.join_calls == []
        assert src.retune_calls == 1
        assert src._fc == 5800e6
        assert eng._lock_tuned == 5800e6
    finally:
        eng._stop_reader()
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == 10e6
