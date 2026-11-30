"""LOCK later field must not hop the LO on a live reader."""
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

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        self.set_center_freq_hz.append(float(hz))
        super().set_center_freq(hz)


def test_do_lock_later_field_does_not_set_center_freq(monkeypatch):
    """#101 / #119 `_start_reader` *does* hop via settled
    `retune_and_read` and does not `src.set_center_freq`.
    BladeRF `retune_and_read` *internally* `set_center_freq`
    then dumps `settle_us`; engine-level MockSource sets `_fc`
    inside retune without calling the setter. #124 after stop,
    `_do_lock` restarts because `_ring is None` and does not
    `set_center_freq` next to `_start_reader` *inside* the
    ring-None block. #91 / #115 / #121 a later field keeps
    the live ring (skips start) and a short snapshot returns
    without `_lock_n++`. The missing half: that later-field
    miss must not `src.set_center_freq`. The LO owner is
    start's settled dump, not a leftover PLL write on every
    field. A leftover `self.src.set_center_freq(want)`
    (copy-paste from `BladeRF.retune_and_read` / Sweep) at
    the top of `_do_lock` would pass #124 (that leftover sits
    beside start, which this field skips) and still hop the
    PLL without the settle dump on every field — extra
    `bladerf_set_frequency` races live `sync_rx` (#27 ERR_IO
    / NIOS) while the ring still looks primed
    (`retune_calls==1`, same thread). Direct `_do_lock` after
    `_start_reader` + leftover LO at 1.28 GHz; occupancy /
    decode stay out. Freeze the IQ thread. Src fs matches
    `video.sample_rate` so the 1 Hz restart (#2) does not
    fire. File pacing (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src._fc = 1280e6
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
        assert src.set_center_freq_calls == 0
        assert src._fc == 5800e6
        assert src.retune_calls == 1
        src._fc = 1280e6
        assert eng._lock_tuned == 5800e6
        eng._do_lock()
        assert eng._reader_thread is leftover
        assert eng._ring is dump
        assert dump.filled == ten_ms
        assert leftover.started == 1
        assert leftover.join_calls == []
        assert src.retune_calls == 1
        assert src.set_center_freq_calls == 0
        assert src.set_center_freq_hz == []
        assert src._fc == 1280e6
        assert src.center_freq == 1280e6
        assert src.set_sample_rate_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._lock_tuned == 5800e6
        assert eng._lock_n == 0
        assert eng._reader_err is None
    finally:
        eng._stop_reader()
        assert src.set_center_freq_calls == 0
        assert src._fc == 1280e6
