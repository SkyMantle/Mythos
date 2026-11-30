"""LOCK later field must not rewrite the sample clock on a live reader."""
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


def test_do_lock_later_field_does_not_set_sample_rate(monkeypatch):
    """#2 / `_do_lock` *does* `set_sample_rate(fs_want)` when
    `abs(src.sample_rate - fs_want) > 1` (the 1 Hz gate). #50
    `_run` *does* `set_sample_rate` once after open. #116
    `_start_reader` does not `set_sample_rate`. #124 after
    stop, `_do_lock` restarts because `_ring is None` and does
    not rewrite fs when it already matches (leftover next to
    `_start_reader` *inside* the ring-None block). #91 / #115
    / #121 a later field of the *same* hold keeps the live
    ring (skips start) and a short snapshot (`filled==10 ms`
    vs shipped `capture_ms=80`) returns without `_lock_n++`.
    The missing half: that later-field miss must not
    `src.set_sample_rate`. The 1 Hz gate is the clock owner,
    not the field. A leftover `self.src.set_sample_rate(
    fs_want)` (copy-paste from `_run` / the >1 Hz branch) at
    the top of `_do_lock` would pass #124 (that leftover sits
    beside start, which this field skips) and still restart
    the bladeRF RX stream (`_config_stream`) on every field
    while fs already matches — PLL dump races the live
    `sync_rx` (#27 ERR_IO / NIOS), DecodeState reseeds if the
    stream flaps, tracking never shrinks, the ring still
    looks primed (`retune_calls==1`, same thread). Direct
    `_do_lock` after `_start_reader`; occupancy / decode stay
    out. Freeze the IQ thread. Src fs matches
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
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == fs
        assert src.retune_calls == 1
        eng._do_lock()
        assert eng._reader_thread is leftover
        assert eng._ring is dump
        assert dump.filled == ten_ms
        assert leftover.started == 1
        assert leftover.join_calls == []
        assert src.retune_calls == 1
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._lock_tuned == 5800e6
        assert eng._lock_n == 0
        assert eng._reader_err is None
    finally:
        eng._stop_reader()
        assert src.set_sample_rate_calls == 0
        assert src.sample_rate == fs
