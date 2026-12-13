"""Lock command must retune without starting a recording the click never owned."""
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


def test_lock_command_without_rec_does_not_rec_start(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`. #14 `lock`
    *does* `_rec_stop` only when a roll is live — without one
    that branch is skipped. #141 lock already pins no
    `_stop_reader`. The leftover-rec sibling already pins no
    `_rec_start` *after* rec_stop. The missing half: a channel
    click with `_rec is None` must not `_rec_start` either. A
    leftover `self._rec_start()` (copy-paste from the rec_start
    command, or before the rec-stop tuple) would pass the
    leftover-rec sibling (`_rec is not None` makes start a
    no-op, then rec_stop still looks ordered) and still spawn
    ffmpeg on every lock click while USB is in `sync_rx` —
    `_rec` is live while `_lock_tuned is None` and the next
    field PLL-dumps into a file the operator never asked for.
    Direct `_handle_command("lock")` after `_start_reader`
    with no recording; neighbor 5843e6. Mode LOCK so leftover
    would spawn ffmpeg rather than emit «спершу стань на
    канал». Occupancy / decode stay out. Freeze the IQ thread.
    Wrap `_rec_start` so leftover-instead-of-return cannot
    hang (and cannot spawn ffmpeg). Wrap `_rec_stop` so a
    leftover start cannot hide as a stop. Did not pin join
    timeout=2 (#10). File pacing (#102) is not pinned.
    Engine.stop() vs ffmpeg finalize (#109) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    rec_start_calls = []
    rec_stop_calls = []
    orig_rec_start = eng._rec_start
    orig_rec_stop = eng._rec_stop

    def _rec_start(*a, **k):
        rec_start_calls.append((a, k))
        eng._stop.set()
        # Do not call orig: leftover start would spawn ffmpeg
        # on every lock click while USB is in sync_rx.

    def _rec_stop(*a, **k):
        rec_stop_calls.append((a, k))
        return orig_rec_stop(*a, **k)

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
        assert rec_stop_calls == []
        assert eng._rec is None
        eng._rec_start = _rec_start
        eng._rec_stop = _rec_stop
        eng._handle_command("lock", {"freq_hz": 5843e6})
        assert rec_start_calls == []
        assert rec_stop_calls == []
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
        assert all("спершу стань на канал" not in t for t in texts)
        assert all("запис:" not in t for t in texts)
    finally:
        eng._rec_start = orig_rec_start
        eng._rec_stop = orig_rec_stop
        eng._stop_reader()
        assert rec_start_calls == []
        assert rec_stop_calls == []
        assert eng._rec is None
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 1
