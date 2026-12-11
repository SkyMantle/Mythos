"""Sweep command must join the IQ thread before it stops a recording."""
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


class _LeftoverRec:
    """LOCK ffmpeg session Sweep must stop after join, not during it."""

    def __init__(self):
        self.stop_calls = 0
        self.started_at = 0.0
        self.path = "/tmp/leftover-lock.mp4"

    def stop(self):
        self.stop_calls += 1
        return {
            "path": self.path,
            "bytes": 1_000_000,
            "seconds": 1.0,
            "kbps": 100.0,
            "frames": 5,
            "error": "",
        }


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


def test_sweep_command_stop_reader_does_not_rec_stop(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`. #50 `_run`
    `finally` *does* `_stop_reader()` then `_rec_stop()` then
    `src.close()`. Sweep / lock commands *do* `_rec_stop` when a
    roll is live — the recording is bound to one channel. #137
    `_stop_reader` already pins no `_rec_start`. #139 later field
    already pins no `_rec_stop` but never calls `_stop_reader`
    (live ring). The missing half: Sweep's `_stop_reader` itself
    must not `_rec_stop`. Sweep *does* `_rec_stop` *after*
    `_stop_reader` returns. A leftover `self._rec_stop()` inside
    `_stop_reader` (copy-paste from that trailing call / `_run`
    finally) finalizes ffmpeg (pump join timeout=2, then
    `wait(timeout=10)`) *during* join timeout=2 while USB is
    still in `sync_rx` — `_rec is None` when the command's own
    `_rec_stop` runs, so teardown still looks ordered. Direct
    `_handle_command("sweep")` after `_start_reader` + leftover
    recording; mode LOCK. Occupancy / decode stay out. Freeze
    the IQ thread. Wrap `_stop_reader` so leftover-instead-of-
    join is visible (rec still live when join returns). Wrap
    `_rec_stop` so leftover-instead-of-join cannot hang. Did
    not pin join timeout=2 (#10). File pacing (#102) is not
    pinned. Engine.stop() vs ffmpeg finalize (#109) is not
    pinned. Sweep leftover `_afc` / `_acc` is draft #22 and is
    not pinned.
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
    leftover = _LeftoverRec()
    rec_stop_calls = []
    rec_stop_during_stop: list[int] = []
    rec_after_stop: list = []
    orig_rec_stop = eng._rec_stop
    orig_stop_reader = eng._stop_reader

    def _rec_stop(*a, **k):
        rec_stop_calls.append((a, k))
        return orig_rec_stop(*a, **k)

    def _stop_reader(*a, **k):
        before = len(rec_stop_calls)
        orig_stop_reader(*a, **k)
        rec_stop_during_stop.append(len(rec_stop_calls) - before)
        rec_after_stop.append(eng._rec)

    try:
        eng._start_reader(5800e6, fs, 0.5)
        leftover_th = eng._reader_thread
        dump = eng._ring
        ev = eng._reader_stop
        ten_ms = max(2048, int(fs * 0.01))
        assert leftover_th is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert rec_stop_calls == []
        assert leftover.stop_calls == 0
        eng._rec = leftover
        eng._rec_stop = _rec_stop
        eng._stop_reader = _stop_reader
        eng._handle_command("sweep", {})
        assert rec_stop_during_stop == [0]
        assert rec_after_stop == [leftover]
        assert rec_stop_calls == [((), {})]
        assert leftover.stop_calls == 1
        assert eng._rec is None
        assert eng.state.mode == "SWEEP"
        assert eng.state.lock_target is None
        assert eng.state.auto is False
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover_th.join_calls != []
        assert ev.is_set()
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
        assert src.set_sample_rate_calls == 0
        assert src.retune_calls == 1
        assert src.retune_hz == [5800e6]
        assert src.retune_n == [ten_ms]
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
        texts = _notice_texts(eng)
        assert any("leftover-lock.mp4" in t for t in texts)
        assert all("спершу стань на канал" not in t for t in texts)
    finally:
        eng._rec_stop = orig_rec_stop
        eng._stop_reader = orig_stop_reader
        eng._stop_reader()
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
