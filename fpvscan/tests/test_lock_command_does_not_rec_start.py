"""Lock command must stop a recording without starting a new one."""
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


class _LeftoverRec:
    """LOCK ffmpeg session a channel click *does* stop, without starting another."""

    def __init__(self):
        self.stop_calls = 0
        self.start_calls = 0
        self.started_at = 0.0
        self.path = "/tmp/leftover-lock.mp4"

    def start(self):
        self.start_calls += 1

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


def test_lock_command_does_not_rec_start(monkeypatch):
    """#14 `lock` command *does* `_rec_stop` when a roll is live
    (two VTx must not mux into one file). #14 `rec_start` command
    *does* `_rec_start()`. #141 lock already pins no `_stop_reader`.
    The missing half: lock itself must not `_rec_start` after that
    stop. A leftover `self._rec_start()` (copy-paste from the
    rec_start command) after rec_stop would spawn ffmpeg on the
    old IQ stream while mode is already LOCK and `lock_target`
    has moved — `_rec` is live while `_lock_tuned is None` and
    the next field `_start_reader` PLL-dumps + reseeds
    DecodeState against a file the operator never asked for.
    Direct `_handle_command("lock")` after `_start_reader` +
    leftover recording; neighbor 5843e6 so a leftover start
    would mux the live 5800e6 ring. Mode LOCK. Occupancy /
    decode stay out. Freeze the IQ thread. Wrap `_rec_start`
    so leftover-instead-of-rec-stop cannot hang (and cannot
    spawn ffmpeg). Wrap `_rec_stop` so leftover-instead-of-
    start is visible (`_rec is None` when rec_start would
    fire). Did not pin join timeout=2 (#10). File pacing
    (#102) is not pinned. Engine.stop() vs ffmpeg finalize
    (#109) is not pinned. Auto-peek leaving recordings is
    draft #20 and is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    leftover = _LeftoverRec()
    rec_start_calls = []
    rec_stop_calls = []
    rec_after_stop: list = []
    orig_rec_start = eng._rec_start
    orig_rec_stop = eng._rec_stop

    def _rec_start(*a, **k):
        rec_start_calls.append((a, k))
        eng._stop.set()
        # Do not call orig: leftover start would spawn ffmpeg
        # on the old IQ stream after rec_stop nulls `_rec`.

    def _rec_stop(*a, **k):
        rec_stop_calls.append((a, k))
        orig_rec_stop(*a, **k)
        rec_after_stop.append(eng._rec)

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
        assert rec_start_calls == []
        assert leftover.stop_calls == 0
        eng._rec = leftover
        eng._rec_start = _rec_start
        eng._rec_stop = _rec_stop
        eng._handle_command("lock", {"freq_hz": 5843e6})
        assert rec_start_calls == []
        assert rec_stop_calls == [((), {})]
        assert rec_after_stop == [None]
        assert leftover.stop_calls == 1
        assert leftover.start_calls == 0
        assert eng._rec is None
        assert eng.state.mode == "LOCK"
        assert eng.state.lock_target == 5843e6
        assert eng.state.auto is False
        assert eng._lock_tuned is None
        assert eng._acc is None
        assert eng._afc == 0.0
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
        assert any("leftover-lock.mp4" in t for t in texts)
        assert all("спершу стань на канал" not in t for t in texts)
        assert all("запис:" not in t for t in texts)
    finally:
        eng._rec_start = orig_rec_start
        eng._rec_stop = orig_rec_stop
        eng._stop_reader()
        assert rec_start_calls == []
        assert leftover.start_calls == 0
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
