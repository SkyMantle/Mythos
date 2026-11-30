"""LOCK later field must not dump a settled retune on a live reader."""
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


def test_do_lock_later_field_does_not_retune_and_read(monkeypatch):
    """#101 / #119 `_start_reader` *does* the PLL dump via
    `retune_and_read` (not `_grab` / fast, not `src.read`).
    #108 / #110 / #114 the USB producer *does* `src.read` 5 ms
    chunks after that dump. #124 `_reader_loop` / `_stop_reader`
    do not `retune_and_read`. #124 after stop, `_do_lock`
    *does* dump once more because `_ring is None` restarts
    start (`retune_calls==2`). #91 / #115 / #121 a later field
    keeps the live ring (skips start) and a short snapshot
    returns without `_lock_n++`. The missing half: that
    later-field miss must not `src.retune_and_read`. The live
    hold is snapshot-from-ring, not another hop+settle dump.
    A leftover `self.src.retune_and_read(want, …)` (copy-paste
    from start) at the top of `_do_lock` would pass #124
    after-stop (that path *expects* a second dump from start)
    and still hop+dump on every field while the orphan is in
    `sync_rx` (#27 ERR_IO / NIOS) — extra `set_center_freq` +
    `settle_us` skip on a live RX stream. The hold still looks
    live (`retune_calls` grew, same thread, same ring). Direct
    `_do_lock` after `_start_reader`; occupancy / decode stay
    out. Freeze the IQ thread. Wrap `retune_and_read` so a
    leftover dump cannot hang the field. Src fs matches
    `video.sample_rate` so the 1 Hz restart (#2) does not
    fire. File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    try:
        eng.state.mode = "LOCK"
        eng.state.lock_target = 5800e6
        eng._start_reader(5800e6, fs, 0.5)
        leftover = eng._reader_thread
        dump = eng._ring
        ten_ms = max(2048, int(fs * 0.01))
        field = int(fs * 0.080)
        assert leftover is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert dump.filled < field
        assert src.retune_calls == 1
        assert src.retune_n == [ten_ms]
        assert src.retune_hz == [5800e6]
        assert src._fc == 5800e6
        orig_retune = src.retune_and_read

        def _retune(hz, n):
            eng._reader_stop.set()
            return orig_retune(hz, n)

        src.retune_and_read = _retune
        eng._do_lock()
        assert eng._reader_thread is leftover
        assert eng._ring is dump
        assert dump.filled == ten_ms
        assert leftover.started == 1
        assert leftover.join_calls == []
        assert src.retune_calls == 1
        assert src.retune_n == [ten_ms]
        assert src.retune_hz == [5800e6]
        assert src._fc == 5800e6
        assert src.set_sample_rate_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._lock_tuned == 5800e6
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._reader_stop.is_set()
    finally:
        eng._stop_reader()
        assert src.retune_calls == 1
        assert src._fc == 5800e6
