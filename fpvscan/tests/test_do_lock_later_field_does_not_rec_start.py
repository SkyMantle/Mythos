"""LOCK later field must not start a recording the live ring never owned."""
from __future__ import annotations

from queue import Empty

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
        self.set_center_freq_calls = 0
        self.close_calls = 0
        self.open_calls = 0
        self.retune_n: list[int] = []
        self.retune_hz: list[float] = []
        self.read_calls = 0
        self.read_n: list[int] = []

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

    def read(self, n: int):
        self.read_calls += 1
        self.read_n.append(int(n))
        return super().read(n)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


def _notice_texts(eng) -> list[str]:
    out = []
    while True:
        try:
            ev = eng.events.get_nowait()
        except Empty:
            break
        if ev.get("type") == "notice":
            out.append((ev.get("data") or {}).get("text", ""))
    return out


def test_do_lock_later_field_does_not_rec_start(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`. #50 `_run`
    `finally` *does* `_rec_stop()` after `_stop_reader` and
    before `src.close`. #137 inspect / later hop / `_run`
    `finally` / `_stop_reader` already pin no `_rec_start`.
    #91 / #115 / #121 a later field of the *same* hold keeps
    the live ring (skips start) and a short snapshot
    (`filled==10 ms` vs shipped `capture_ms=80`) returns
    without `_lock_n++`. The missing half: that later-field
    miss must not `_rec_start`. A leftover
    `self._rec_start()` (copy-paste from the rec_start
    command) at the top of `_do_lock` would pass #137 stop
    (teardown never hits it) and still start ffmpeg on every
    field while the USB producer is in `sync_rx` (join
    timeout=2) — `_rec` is live while the ring still looks
    primed (`retune_calls==1`, same thread). Direct `_do_lock`
    after `_start_reader`; mode LOCK so leftover would spawn
    ffmpeg rather than emit «спершу стань на канал». Occupancy
    / decode stay out. Freeze the IQ thread. Wrap `_rec_start`
    so leftover-instead-of-snapshot cannot hang the field
    (and cannot spawn ffmpeg). Src fs matches
    `video.sample_rate` so the 1 Hz restart (#2) does not
    fire. File pacing (#102) is not pinned. Engine.stop() vs
    ffmpeg finalize (#109) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.gain = 15.0
    src.bias = True
    src.opened = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    rec_start_calls = []
    orig_rec_start = eng._rec_start

    def _rec_start(*a, **k):
        rec_start_calls.append((a, k))
        eng._stop.set()
        # Do not call orig: leftover start would spawn ffmpeg
        # on every later field while USB is in sync_rx.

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
        assert rec_start_calls == []
        assert eng._rec is None
        assert src.retune_calls == 1
        eng._rec_start = _rec_start
        eng._do_lock()
        assert rec_start_calls == []
        assert eng._rec is None
        assert eng._reader_thread is leftover
        assert eng._ring is dump
        assert dump.filled == ten_ms
        assert leftover.started == 1
        assert leftover.join_calls == []
        assert src.retune_calls == 1
        assert src.retune_hz == [5800e6]
        assert src.retune_n == [ten_ms]
        assert src.read_calls == 0
        assert src.read_n == []
        assert src.set_gain_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_bias_tee_calls == 0
        assert src.set_center_freq_calls == 0
        assert src.set_sample_rate_calls == 0
        assert src.open_calls == 0
        assert src.close_calls == 0
        assert src.opened is True
        assert eng._lock_tuned == 5800e6
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
        texts = _notice_texts(eng)
        assert all("спершу стань на канал" not in t for t in texts)
        assert all("запис:" not in t for t in texts)
    finally:
        eng._rec_start = orig_rec_start
        eng._stop_reader()
        assert rec_start_calls == []
        assert eng._rec is None
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
