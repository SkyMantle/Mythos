"""LOCK stop-reader must drop the IQ thread without starting a recording."""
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


def test_stop_reader_does_not_rec_start(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`. #50 `_run`
    `finally` *does* `_stop_reader()` then `_rec_stop()` then
    `src.close()`. Sweep command *does* `_stop_reader`.
    `#101` / `#119` `_start_reader` *does* `_stop_reader`
    before the settled dump. Teardown is Event+join+null
    ring, not a recording start — `_stop_reader` must not
    `_rec_start`. A leftover `self._rec_start()` (copy-paste
    from the rec_start command) inside `_stop_reader` starts
    ffmpeg while an orphan is still in `sync_rx` (join
    timeout=2), or after the ring is nulled on every AFC /
    1 Hz restart (`_start_reader` calls `_stop_reader` first)
    — Sweep `_grab` then races that spawn, or `_rec` is live
    while the handle is still open (`opened is True`,
    `close_calls==0`). Direct `_start_reader` then
    `_stop_reader`; mode LOCK so leftover `_rec_start` would
    spawn ffmpeg rather than emit «спершу стань на канал».
    Occupancy / decode stay out. Freeze the IQ thread. Wrap
    `_rec_start` so leftover-instead-of-join cannot hang
    teardown (and cannot spawn ffmpeg). Did not pin join
    timeout=2 (#10). File pacing (#102) is not pinned.
    Engine.stop() vs ffmpeg finalize (#109) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=10e6)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    eng.state.mode = "LOCK"
    eng.state.lock_target = 5800e6
    rec_start_calls = []
    orig_rec_start = eng._rec_start

    def _rec_start(*a, **k):
        rec_start_calls.append((a, k))
        eng._stop.set()
        # Do not call orig: leftover start would spawn ffmpeg
        # on every `_start_reader` hop (`_stop_reader` first).

    eng._rec_start = _rec_start
    try:
        assert src.opened is True
        assert src.close_calls == 0
        eng._start_reader(5800e6, fs, 0.5)
        leftover = eng._reader_thread
        dump = eng._ring
        ev = eng._reader_stop
        ten_ms = max(2048, int(fs * 0.01))
        assert leftover is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert rec_start_calls == []
        assert eng._rec is None
        assert src.opened is True
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.retune_calls == 1
        assert src.retune_hz == [5800e6]
        assert src.retune_n == [ten_ms]
        eng._stop_reader()
        assert rec_start_calls == []
        assert eng._rec is None
        assert src.opened is True
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.read_calls == 0
        assert src.read_n == []
        assert src.set_gain_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_bias_tee_calls == 0
        assert src.set_center_freq_calls == 0
        assert eng._reader_thread is None
        assert eng._ring is None
        assert eng._ring is not dump
        assert leftover.join_calls != []
        assert ev.is_set()
        assert src.retune_calls == 1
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
