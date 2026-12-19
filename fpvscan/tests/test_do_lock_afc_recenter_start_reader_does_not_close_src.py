"""LOCK AFC recenter must retune the drifted LO without dropping USB."""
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
    """LOCK ffmpeg session an AFC recenter must keep, without closing USB."""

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


def test_do_lock_afc_recenter_start_reader_does_not_close_src(monkeypatch):
    """#50 `_run` `finally` *does* `src.close()` after
    stop-then-rec-stop — process teardown, not a hop.
    Sweep / lock / rec_stop / USB-err / 1 Hz / want-changed
    / ring-None already pin no `src.close`. #2 1 Hz *does*
    `_stop_reader` then `set_sample_rate` then
    `_start_reader` on a real fs change (ring gone, same
    want, two joins). #146 want-changed *does*
    `_stop_reader` then `retune_and_read` on a live hold
    whose leftover tune no longer matches (neighbor R6).
    #147 ring-None *does* `_stop_reader` then
    `retune_and_read` on the leftover tune after Sweep /
    peek-expiry (`_ring is None`, `_lock_tuned == want`).
    The missing half: `_do_lock` AFC `if lim > 0 and
    abs(self._afc) > lim * recenter_frac: _start_reader(
    f + off + self._afc)` then `_lock_tuned = want` *does*
    `_stop_reader` then `retune_and_read` on the drifted
    LO while the leftover tune still matches the channel
    — and that `_start_reader` hop must not `src.close`.
    A leftover `self.src.close()` (copy-paste from `_run`
    finally) after that join drops USB while `_start_reader`
    is about to `retune_and_read` on the drifted LO, then
    `_lock_tuned` is rewritten back to `want` which is
    *not* the retune freq — `opened is False` while the
    new dump still looks primed (`retune_calls==2`,
    `_lock_tuned` still 5800e6, `set_sample_rate_calls==0`)
    — ERR_NODEV / NIOS. Direct `_do_lock` after
    `_start_reader` on F4 5800e6 + leftover recording +
    leftover `_afc` past `afc_recenter_frac`. Src fs
    already matches `video.sample_rate` so the 1 Hz
    restart does not fire. Ring stays live and leftover
    tune still matches, so want-changed / ring-None do
    not fire. Snapshot is long enough for the field so
    AFC runs (zeros IQ keeps `freq_error_hz` at 0, so
    leftover `_afc` is not pulled back below the
    threshold). Freeze the IQ thread. Wrap `close` so
    leftover-instead-of-join cannot hang the hop. Wrap
    `_rec_stop` so leftover-instead-of-close is visible
    (handle still open / rec still live when rec_stop
    would have returned). Wrap `_stop_reader` so leftover-
    instead-of-join is visible (handle still open / rec
    still live when join returns; one call:
    `_start_reader`'s join of the leftover thread, not
    1 Hz's extra mismatch join and not want-changed's
    neighbor join). `_run` finally *does* `src.close` so
    do not pin the inverse. Did not pin join timeout=2
    (#10). File pacing (#102) is not pinned.
    Engine.stop() vs ffmpeg finalize (#109) is not
    pinned. Did not pin leftover `_reader_err` after
    Sweep (#84). Did not pin the `lim <= 0` AFC sibling.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=5, ring_seconds=0.5, idle_ms=0,
                      afc=True)
    leftover = _LeftoverRec()
    close_calls_wrap = []
    rec_stop_calls = []
    opened_after_stop: list[bool] = []
    close_during_join: list[int] = []
    opened_after_join: list[bool] = []
    rec_after_join: list = []
    orig_close = src.close
    orig_rec_stop = eng._rec_stop
    orig_stop_reader = eng._stop_reader
    afc = 4e6
    drifted = 5800e6 + afc

    def _close(*a, **k):
        close_calls_wrap.append((a, k))
        eng._stop.set()
        return orig_close(*a, **k)

    def _rec_stop(*a, **k):
        rec_stop_calls.append((a, k))
        orig_rec_stop(*a, **k)
        opened_after_stop.append(src.opened)
        eng._stop.set()

    def _stop_reader(*a, **k):
        before = len(close_calls_wrap)
        orig_stop_reader(*a, **k)
        close_during_join.append(len(close_calls_wrap) - before)
        opened_after_join.append(src.opened)
        rec_after_join.append(eng._rec)

    try:
        eng.state.mode = "LOCK"
        eng.state.lock_target = 5800e6
        eng._start_reader(5800e6, fs, 0.5)
        first = eng._reader_thread
        dump = eng._ring
        ten_ms = max(2048, int(fs * 0.01))
        field = int(fs * 0.005)
        assert first is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert dump.filled >= field
        assert src.opened is True
        assert src.close_calls == 0
        assert leftover.stop_calls == 0
        assert src.retune_calls == 1
        assert src.sample_rate == fs
        assert abs(src.sample_rate - fs) <= 1.0
        assert eng._lock_tuned == 5800e6
        eng._afc = afc
        eng._rec = leftover
        src.close = _close
        eng._rec_stop = _rec_stop
        eng._stop_reader = _stop_reader
        eng._do_lock()
        second = eng._reader_thread
        new_dump = eng._ring
        assert close_calls_wrap == []
        assert close_during_join == [0]
        assert opened_after_join == [True]
        assert rec_after_join == [leftover]
        assert rec_stop_calls == []
        assert opened_after_stop == []
        assert leftover.stop_calls == 0
        assert leftover.start_calls == 0
        assert eng._rec is leftover
        assert second is not None
        assert second is not first
        assert second.started == 1
        assert second.join_calls == []
        assert first.join_calls != []
        assert new_dump is not None
        assert new_dump is not dump
        assert new_dump.filled == ten_ms
        assert src.retune_calls == 2
        assert src.retune_hz == [5800e6, drifted]
        assert src.retune_n == [ten_ms, ten_ms]
        assert src.set_sample_rate_calls == 0
        assert src.set_sample_rate_hz == []
        assert src.sample_rate == fs
        assert src._fc == drifted
        assert src.read_calls == 0
        assert src.read_n == []
        assert src.set_gain_calls == 0
        assert src.gain == 15.0
        assert src.bias is True
        assert src.set_bias_tee_calls == 0
        assert src.set_center_freq_calls == 0
        assert src.open_calls == 1
        assert src.close_calls == 0
        assert src.opened is True
        assert eng._lock_tuned == 5800e6
        assert eng._afc == 0.0
        assert eng._lock_n == 1
        assert eng._reader_err is None
        assert not eng._stop.is_set()
        texts = _notice_texts(eng)
        assert all("leftover-lock.mp4" not in t for t in texts)
        assert all("спершу стань на канал" not in t for t in texts)
        assert all("запис:" not in t for t in texts)
    finally:
        src.close = orig_close
        eng._rec_stop = orig_rec_stop
        eng._stop_reader = orig_stop_reader
        eng._stop_reader()
        assert close_calls_wrap == []
        assert leftover.start_calls == 0
        assert leftover.stop_calls == 0
        assert eng._rec is leftover
        assert src.close_calls == 0
        assert src.opened is True
        assert src.retune_calls == 2
