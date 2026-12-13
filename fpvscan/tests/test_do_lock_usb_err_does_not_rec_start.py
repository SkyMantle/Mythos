"""LOCK USB-err teardown must re-raise without starting a recording."""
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


def test_do_lock_usb_err_does_not_rec_start(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`. #50 `_run`
    `finally` *does* `_stop_reader()` then `_rec_stop()` then
    `src.close()`. #112 `_reader_loop` stashes the USB
    exception; #73 `_start_reader` clears what it inherits.
    #137 `_stop_reader` itself already pins no `_rec_start`.
    #141 USB-err already pins no `_rec_stop` / no `src.close`
    after that join. The missing half: the USB-died path in
    `_do_lock` *does* `_stop_reader` then re-raises — that
    raise must not `_rec_start`. A leftover `self._rec_start()`
    after `_stop_reader` (copy-paste from the rec_start
    command) starts ffmpeg against a dying USB stream while
    re-raising — `_rec` is live when `_run` sleeps and retries
    `_start_reader` → `retune_and_read` on a handle that is
    about to drop, and `finally`'s `_rec_stop` then finalizes
    a roll nobody started. Direct `_do_lock` after
    `_start_reader` + leftover `_reader_err` with `_rec is
    None` so leftover start would spawn (mode LOCK) rather
    than no-op. Src fs matches so the 1 Hz restart does not
    fire. Occupancy / decode stay out (10 ms dump vs 80 ms
    field). Freeze the IQ thread. Wrap `_stop_reader` so
    leftover-instead-of-join is visible (rec still None when
    join returns). Wrap `_rec_start` so leftover-instead-of-
    raise cannot hang (and cannot spawn ffmpeg). Do not pin
    stale leftover `_reader_err` after Sweep (#84). File
    pacing (#102) is not pinned. Die-after-8 (#99) is not
    pinned. Engine.stop() vs ffmpeg finalize (#109) is not
    pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    rec_start_calls = []
    rec_start_during_stop: list[int] = []
    rec_after_stop: list = []
    orig_rec_start = eng._rec_start
    orig_stop_reader = eng._stop_reader

    def _rec_start(*a, **k):
        rec_start_calls.append((a, k))
        eng._stop.set()
        # Do not call orig: leftover start would spawn ffmpeg
        # against a dying USB stream while re-raising.

    def _stop_reader(*a, **k):
        before = len(rec_start_calls)
        orig_stop_reader(*a, **k)
        rec_start_during_stop.append(len(rec_start_calls) - before)
        rec_after_stop.append(eng._rec)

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
        assert rec_start_calls == []
        assert eng._rec is None
        eng._reader_err = _UsbDrop("USB drop")
        eng._rec_start = _rec_start
        eng._stop_reader = _stop_reader
        with pytest.raises(_UsbDrop, match="USB drop"):
            eng._do_lock()
        assert rec_start_during_stop == [0]
        assert rec_after_stop == [None]
        assert rec_start_calls == []
        assert eng._rec is None
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover_th.join_calls != []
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
        assert all("спершу стань на канал" not in t for t in texts)
        assert all("запис:" not in t for t in texts)
    finally:
        eng._rec_start = orig_rec_start
        eng._stop_reader = orig_stop_reader
        eng._stop_reader()
        assert rec_start_calls == []
        assert eng._rec is None
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
