"""Engine teardown must close the handle without a leftover LO/clock hop."""
from __future__ import annotations

import time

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
        self.set_sample_rate_hz: list[float] = []
        self.close_calls = 0
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []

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

    def close(self):
        self.close_calls += 1
        super().close()


def test_run_finally_does_not_hop_lo_or_clock(monkeypatch):
    """#50 `_run` *does* `set_sample_rate` once after open, then
    `_stop_reader` / `_rec_stop` / `src.close` in that order
    in `finally`. #19 / #50 pin the close. #101 / #119 start
    *does* hop via settled `retune_and_read`. #2 / `_do_lock`
    *does* `set_sample_rate` on >1 Hz mismatch. #125
    `_stop_reader` itself does not hop LO/clock. The missing
    half: `_run` `finally` must not `src.set_center_freq` /
    extra `set_sample_rate` / `retune_and_read` before
    `src.close()`. Process teardown is stop-then-close, not a
    leftover PLL / `_config_stream` hop on a handle that is
    about to vanish. A leftover `self.src.set_center_freq(
    self._lock_tuned)` / `set_sample_rate(video.sample_rate)`
    / `retune_and_read(...)` (copy-paste from start / `_run`
    after open / Sweep) in `finally` hops without the settle
    dump while an orphan may still be in `sync_rx` (#27
    ERR_IO / NIOS), or restarts the RX stream on every
    process stop. The teardown still looks live (`close`
    happened, thread is None). Direct `_run` with `_stop`
    already set + leftover LO at 1.28 GHz so the loop never
    starts a reader; occupancy / decode stay out. Freeze the
    IQ thread. Wrap `retune_and_read` so a leftover dump
    cannot hang `finally`. Did not pin join timeout=2 (#10).
    File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=10e6)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    orig_retune = src.retune_and_read

    def _retune(hz, n):
        eng._reader_stop.set()
        return orig_retune(hz, n)

    src.retune_and_read = _retune
    eng._stop.set()
    t0 = time.perf_counter()
    eng._run()
    assert time.perf_counter() - t0 < 2.0
    assert src.close_calls == 1
    assert src.opened is False
    assert src.set_sample_rate_calls == 1
    assert src.set_sample_rate_hz == [fs]
    assert src.sample_rate == fs
    assert src.retune_calls == 0
    assert src.retune_n == []
    assert src.retune_hz == []
    assert src.set_center_freq_calls == 0
    assert src.set_center_freq_hz == []
    assert src._fc == 1280e6
    assert src.center_freq == 1280e6
    assert eng._reader_thread is None
    assert eng._ring is None
    assert eng._lock_n == 0
    assert eng._reader_err is None
    assert eng._lock_tuned is None
