"""rec_stop with no roll must return without dropping the USB handle."""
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


def test_rec_stop_command_without_rec_does_not_close_src(monkeypatch):
    """#14 `rec_stop` command *does* `_rec_stop()` even when
    `_rec is None` (that call no-ops). #50 `_run` `finally`
    *does* `src.close()`. #141 rec_stop already pins no
    `_stop_reader`. #142 leftover-rec sibling already pins no
    `_rec_start`. The leftover-rec sibling of this suite
    already pins no close *after* a live rec_stop. The missing
    half: rec_stop with `_rec is None` must not `src.close`
    either. A leftover `self.src.close()` (copy-paste from
    `_run` finally, or after the no-op rec_stop) would pass the
    leftover-rec sibling (`_rec is not None` makes a gated
    close look ordered next to ffmpeg finalize) and still drop
    USB on a stop click that had nothing to stop — `opened is
    False` while `_lock_tuned` still matches and the next field
    `_do_lock` snapshot / later `_start_reader` hits a dropped
    handle. Direct `_handle_command("rec_stop")` after
    `_start_reader` with no recording; mode LOCK. Occupancy /
    decode stay out. Freeze the IQ thread. Wrap `close` so
    leftover-instead-of-return cannot hang. Wrap `_rec_stop` so
    leftover-instead-of-close is visible (handle still open
    when the no-op returns). Did not pin join timeout=2 (#10).
    File pacing (#102) is not pinned. Engine.stop() vs ffmpeg
    finalize (#109) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    close_calls_wrap = []
    rec_stop_calls = []
    opened_after_stop: list[bool] = []
    orig_close = src.close
    orig_rec_stop = eng._rec_stop

    def _close(*a, **k):
        close_calls_wrap.append((a, k))
        eng._stop.set()
        return orig_close(*a, **k)

    def _rec_stop(*a, **k):
        rec_stop_calls.append((a, k))
        orig_rec_stop(*a, **k)
        opened_after_stop.append(src.opened)

    try:
        eng.state.mode = "LOCK"
        eng.state.lock_target = 5800e6
        eng._start_reader(5800e6, fs, 0.5)
        leftover_th = eng._reader_thread
        dump = eng._ring
        ev = eng._reader_stop
        ten_ms = max(2048, int(fs * 0.01))
        assert leftover_th is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert eng._rec is None
        assert src.opened is True
        assert src.close_calls == 0
        src.close = _close
        eng._rec_stop = _rec_stop
        eng._handle_command("rec_stop", {})
        assert close_calls_wrap == []
        assert rec_stop_calls == [((), {})]
        assert opened_after_stop == [True]
        assert eng._rec is None
        assert eng.state.mode == "LOCK"
        assert eng.state.lock_target == 5800e6
        assert eng._lock_tuned == 5800e6
        assert eng._reader_thread is leftover_th
        assert eng._ring is dump
        assert leftover_th.join_calls == []
        assert leftover_th.started == 1
        assert not ev.is_set()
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
        assert eng._lock_n == 0
        assert eng._reader_err is None
        assert not eng._stop.is_set()
        texts = _notice_texts(eng)
        assert all("спершу стань на канал" not in t for t in texts)
        assert all("запис:" not in t for t in texts)
    finally:
        src.close = orig_close
        eng._rec_stop = orig_rec_stop
        eng._stop_reader()
        assert close_calls_wrap == []
        assert rec_stop_calls == [((), {})]
        assert eng._rec is None
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
