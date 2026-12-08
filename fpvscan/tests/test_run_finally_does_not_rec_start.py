"""Engine teardown must stop a recording without starting a new one."""
from __future__ import annotations

import time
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

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


class _LeftoverRec:
    """LOCK ffmpeg session `_run` finally *does* stop, then must not start."""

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


def test_run_finally_does_not_rec_start(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`. #50 `_run`
    `finally` *does* `_stop_reader()` then `_rec_stop()` then
    `src.close()` — process teardown, not a recording start.
    #128 `finally` does not rewrite VGA/bias. #126 `finally`
    does not hop LO/clock. #134 inspect / later hop already
    pin no `_rec_stop`. The missing half: `_run` `finally`
    itself must not `_rec_start`. A leftover
    `self._rec_start()` (copy-paste from the rec_start
    command) after `_rec_stop` / `src.close` starts ffmpeg
    against a dropped USB handle (ERR_NODEV / NIOS), or
    after `_rec_stop` while the handle is about to vanish —
    `close` still happened, so teardown looks live while a
    new pump races `sync_rx` on a dead board. Direct `_run`
    with `_stop` already set so the loop never starts a
    reader; leftover LOCK recording so `finally` *does*
    `_rec_stop`; mode LOCK so leftover `_rec_start` would
    spawn ffmpeg rather than emit «спершу стань на канал».
    Occupancy / decode stay out. Freeze the IQ thread. Wrap
    `_rec_start` so leftover-instead-of-close cannot hang
    `finally` (and cannot spawn ffmpeg). Wrap
    `retune_and_read` so a leftover dump cannot hang
    `finally`. Did not pin join timeout=2 (#10). File pacing
    (#102) is not pinned. Engine.stop() vs ffmpeg finalize
    (#109) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=10e6)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    leftover = _LeftoverRec()
    eng._rec = leftover
    eng.state.mode = "LOCK"
    eng.state.lock_target = 5800e6
    orig_retune = src.retune_and_read
    rec_start_calls = []
    orig_rec_start = eng._rec_start

    def _retune(hz, n):
        eng._reader_stop.set()
        return orig_retune(hz, n)

    def _rec_start(*a, **k):
        rec_start_calls.append((a, k))
        # Do not call orig: leftover start after close would
        # spawn ffmpeg against a dropped USB handle.

    src.retune_and_read = _retune
    eng._rec_start = _rec_start
    eng._stop.set()
    t0 = time.perf_counter()
    eng._run()
    assert time.perf_counter() - t0 < 2.0
    assert rec_start_calls == []
    assert leftover.stop_calls == 1
    assert eng._rec is None
    assert src.close_calls == 1
    assert src.opened is False
    assert src.open_calls == 1
    assert src.retune_calls == 0
    assert src.retune_n == []
    assert src.set_center_freq_calls == 0
    assert src._fc == 1280e6
    assert src.set_sample_rate_calls == 1
    assert src.sample_rate == fs
    assert eng._reader_thread is None
    assert eng._ring is None
    assert eng._lock_n == 0
    assert eng._reader_err is None
    assert eng._lock_tuned is None
    texts = _notice_texts(eng)
    assert any("leftover-lock.mp4" in t for t in texts)
    assert all("спершу стань на канал" not in t for t in texts)
    assert all(not t.startswith("запис:") for t in texts)
