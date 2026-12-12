"""LOCK USB-err teardown must re-raise without dropping the USB handle."""
from __future__ import annotations

from queue import Empty

import pytest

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
        self.set_sample_rate_hz: list[float] = []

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

    def set_sample_rate(self, hz):
        self.set_sample_rate_hz.append(float(hz))
        super().set_sample_rate(hz)

    def read(self, n: int):
        self.read_calls += 1
        self.read_n.append(int(n))
        return super().read(n)

    def retune_and_read(self, hz: float, n: int):
        self.retune_n.append(int(n))
        self.retune_hz.append(float(hz))
        return super().retune_and_read(hz, n)


class _LeftoverRec:
    """LOCK ffmpeg session a USB-died join must not finalize via close."""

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


class _UsbDrop(RuntimeError):
    """Distinct type so a leftover string/None cannot pass isinstance."""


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


def test_do_lock_usb_err_does_not_close_src(monkeypatch):
    """#50 `_run` `finally` *does* `src.close()` after stop-then-
    rec-stop — process teardown, not the USB-died field.
    #133 inspect already pins no `src.close`. #134 later hop
    already pins no `src.close`. #140 `_stop_reader` itself
    already pins no `_rec_stop` *inside* the join. The missing
    half: the USB-died path in `_do_lock` *does* `_stop_reader`
    then re-raises — that raise must not `src.close`. A leftover
    `self.src.close()` after `_stop_reader` (copy-paste from
    `_run` finally) drops USB while `_run` is about to sleep
    and retry `_do_lock` → `_start_reader` → `retune_and_read`
    on a dropped handle (ERR_NODEV / NIOS) — `opened is False`
    while the retry still looks armed (`_reader_err is None`,
    ring gone). Direct `_do_lock` after `_start_reader` +
    leftover recording + leftover `_reader_err`; src fs matches
    so the 1 Hz restart does not fire. Mode LOCK. Occupancy /
    decode stay out (10 ms dump vs 80 ms field). Freeze the IQ
    thread. Wrap `close` so leftover-instead-of-raise cannot
    hang. Wrap `_stop_reader` so leftover-instead-of-join is
    visible (handle still open when join returns). Do not pin
    stale leftover `_reader_err` after Sweep (#84). File pacing
    (#102) is not pinned. Die-after-8 (#99) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    leftover = _LeftoverRec()
    close_calls_wrap = []
    close_during_stop: list[int] = []
    opened_after_stop: list[bool] = []
    orig_close = src.close
    orig_stop_reader = eng._stop_reader

    def _close(*a, **k):
        close_calls_wrap.append((a, k))
        eng._stop.set()
        return orig_close(*a, **k)

    def _stop_reader(*a, **k):
        before = len(close_calls_wrap)
        orig_stop_reader(*a, **k)
        close_during_stop.append(len(close_calls_wrap) - before)
        opened_after_stop.append(src.opened)

    try:
        eng.state.mode = "LOCK"
        eng.state.lock_target = 5800e6
        eng._start_reader(5800e6, fs, 0.5)
        leftover_th = eng._reader_thread
        dump = eng._ring
        ten_ms = max(2048, int(fs * 0.01))
        field = int(fs * 0.080)
        assert leftover_th is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert dump.filled < field
        assert abs(src.sample_rate - fs) <= 1.0
        assert src.opened is True
        assert src.close_calls == 0
        eng._reader_err = _UsbDrop("USB drop")
        eng._rec = leftover
        src.close = _close
        eng._stop_reader = _stop_reader
        with pytest.raises(_UsbDrop, match="USB drop"):
            eng._do_lock()
        assert close_during_stop == [0]
        assert opened_after_stop == [True]
        assert close_calls_wrap == []
        assert leftover.stop_calls == 0
        assert eng._rec is leftover
        assert src.opened is True
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover_th.join_calls != []
        assert src.read_calls == 0
        assert src.read_n == []
        assert src.set_gain_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_bias_tee_calls == 0
        assert src.set_center_freq_calls == 0
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src.retune_calls == 1
        assert src.retune_hz == [5800e6]
        assert src.retune_n == [ten_ms]
        assert src._fc == 5800e6
        assert eng._lock_tuned == 5800e6
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
        texts = _notice_texts(eng)
        assert all("leftover-lock.mp4" not in t for t in texts)
        assert all("спершу стань на канал" not in t for t in texts)
    finally:
        src.close = orig_close
        eng._stop_reader = orig_stop_reader
        eng._stop_reader()
        assert close_calls_wrap == []
        assert leftover.stop_calls == 0
        assert eng._rec is leftover
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
