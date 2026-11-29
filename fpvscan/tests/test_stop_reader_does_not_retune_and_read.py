"""LOCK stop-reader must drop the ring without a settled retune dump."""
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
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def test_stop_reader_does_not_retune_and_read(monkeypatch):
    """#101 / #119 `_start_reader` *does* the PLL dump via
    `retune_and_read` (not `_grab` / fast, not `src.read`).
    #108 / #110 / #114 the USB producer *does* `src.read` 5 ms
    chunks after that dump. #124 `_reader_loop` does not
    `retune_and_read`. #116 stop does not null `_lock_tuned`.
    The missing half: `_stop_reader` itself must not
    `src.retune_and_read`. Teardown is Event + join + null
    ring, not a hop+settle dump. Sweep command / peek-expiry /
    the >1 Hz fs restart (#2) call stop, then the next
    `_start_reader` dumps via settled retune. A leftover
    `self.src.retune_and_read(self._lock_tuned, …)` (copy-paste
    from start) during teardown hops+dumps while the orphan is
    still in `sync_rx` (#27 ERR_IO / NIOS) — extra
    `set_center_freq` + `settle_us` skip on a live RX stream.
    The teardown still looks live (`thread is None`, ring is
    None, `retune_calls` grew). Direct `_stop_reader` after
    `_start_reader`; occupancy / decode stay out. Freeze the
    IQ thread. Wrap `retune_and_read` so a leftover dump
    cannot hang the join. Did not pin join timeout=2 (#10).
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
        assert src.retune_calls == 1
        assert src.retune_n == [ten_ms]
        assert src.retune_hz == [5800e6]
        assert src._fc == 5800e6
        orig_retune = src.retune_and_read

        def _retune(hz, n):
            ev.set()
            return orig_retune(hz, n)

        src.retune_and_read = _retune
        eng._stop_reader()
        assert src.retune_calls == 1
        assert src.retune_n == [ten_ms]
        assert src.retune_hz == [5800e6]
        assert src._fc == 5800e6
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover.join_calls != []
        assert ev.is_set()
        assert src.set_sample_rate_calls == 0
        assert eng._lock_tuned == 5800e6
    finally:
        eng._stop_reader()
        assert src.retune_calls == 1
        assert src._fc == 5800e6
