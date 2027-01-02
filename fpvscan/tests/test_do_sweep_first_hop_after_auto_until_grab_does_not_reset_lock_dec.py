"""First sweep hop dump after timed auto-peek expiry must not reset leftover `_lock_dec`."""
from __future__ import annotations

import threading
import time
from queue import Empty

import numpy as np

from fpvscan.dsp.cvbs import DecodeState as _OrigDecodeState
from fpvscan.iqbuffer import IQRingBuffer as _OrigRing
from tests.helpers import MockSource, make_engine

_OrigEvent = threading.Event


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
    """LOCK ffmpeg session the first hop dump must keep, without resetting `_lock_dec`."""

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


def _one_hop_plan(eng) -> list[float]:
    """One 5.8 GHz hop so `_do_sweep` is the first hop after auto-until."""
    scan = eng.cfg["scan"]
    scan["start_hz"] = 5800e6
    scan["stop_hz"] = 5818e6
    scan["priority_bands"] = False
    scan["fft_size"] = 256
    scan["averages"] = 1
    scan["auto_peek"] = False
    return eng._sweep_plan()


def test_do_sweep_first_hop_after_auto_until_grab_does_not_reset_lock_dec(
        monkeypatch):
    """`_do_sweep` first hop after timed auto-peek expiry
    *does* `_grab` / `retune_and_read`. Sweep command
    *does* `_stop_reader()`. Auto-until *does*
    `_stop_reader` then mode=SWEEP and does NOT
    reset leftover `_lock_dec`. `_start_reader` *does*
    Event then IQRingBuffer then Thread then DecodeState
    then `_lock_dec = None`. #151 first-hop
    no-close / #153 first-hop no-open / #154 first-hop
    no-rec-stop / #155 first-hop no-rec-start / #156
    first-hop no-stop-reader / #157 first-hop
    no-start-reader / #158 first-hop no-thread-start /
    #160 first-hop no-thread-ctor / #161 first-hop
    no-event-ctor / #163 first-hop no-ring-ctor / #164
    first-hop no-decode-state-ctor already pin no USB / recording /
    stop_reader / start_reader / Thread.start /
    Thread() / Event() / IQRingBuffer() / DecodeState() rewrite *after* that hop. The
    leftover-rec sibling of this suite already pins leftover
    `_lock_dec` identity *after* that first hop returns. The
    missing half: the hop `_grab` itself must not
    assign leftover `self._lock_dec = None`. A leftover
    `_lock_dec = None` inside `_grab`
    (copy-paste from `_start_reader` that constructs
    Event then ring then Thread then DecodeState then
    `_lock_dec = None`, or gated on
    leftover `_lock_n==1` / leftover `_ring is None` /
    leftover `_acc is None` at dump — auto-until *does*
    wipe `_acc` / `_afc` before the hop; Sweep-click
    does not, so #144 never enters this dump with
    `_acc is None`) forces the next LOCK to reseed
    DecodeState via `if self._lock_dec != dec` even when
    leftover `_lock_state` identity is kept during `retune_and_read`.
    A later hop would then reseed from a blank
    DecodeState after this dump already looked primed. #164
    (`decode_state_ctors_after == 0`) and #163
    (`ring_ctors_after == 0`) and #160
    (`thread_ctors_after == 0`) and #158
    (`thread_starts_after == 0`) and #157
    (`start_reader_calls == []`) would pass — #164 never
    counted leftover `_lock_dec` *during* `_grab`. Leftover
    full `_start_reader()` *does* Event then ring then
    dump again (`retune_calls==3`) or leftover-instead-
    of-grab (`retune_calls==2` with `_lock_tuned`
    rewritten, `_ring` live, `_reader_stop` a fresh
    unset Event, `_lock_state` a fresh DecodeState,
    `_lock_dec is None`)
    while the hop still looks primed
    (`_lock_n==1`, `_fc` already the hop, rec still
    leftover). Direct `_do_lock` auto-until Sweep
    then `_do_sweep` on a one-point 5.8 GHz plan +
    leftover recording. Src fs already matches
    `scan.sample_rate` so the 1 Hz restart does not
    fire. Occupancy / decode stay out (zeros, no
    inspect). Freeze the IQ thread. Wrap `_grab` so
    leftover-instead-of-dump is visible
    (`lock_dec_after_grab == [leftover_dec]`, rec still live
    when the dump returns, leftover `_lock_state` identity
    kept, leftover `_ring is None` kept). Wrap DecodeState constructor *after*
    auto-until so leftover-instead-of-grab is
    visible (`decode_state_ctors_after == 0`; leftover
    `_lock_state` identity kept). Wrap IQRingBuffer constructor *after*
    auto-until so leftover-instead-of-grab is
    visible (`ring_ctors_after == 0`). Wrap Event
    constructor *after* auto-until so leftover-instead-
    of-grab is visible (`event_ctors_after == 0`). Wrap
    Thread constructor *after* auto-until so leftover-
    instead-of-grab is visible (`thread_ctors_after
    == 0`). Wrap `_start_reader` so leftover-instead-of-
    grab is visible (`start_reader_calls == []`). Wrap
    `_stop_reader` *after* auto-until's join so a
    leftover full `_start_reader()` cannot hide behind
    Engine `_stop_reader` being a no-op join. Auto-peek
    leaving recordings is draft #20 and is not pinned
    after join. First hop *does* `retune_and_read`.
    Did not pin join timeout=2 (#10). File pacing
    (#102) is not pinned. Engine.stop() vs ffmpeg
    finalize (#109) is not pinned. Did not pin leftover
    `_reader_err` after Sweep (#84).
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=fs)
    src.open()
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=5, ring_seconds=0.5, idle_ms=0,
                      afc=False)
    leftover = _LeftoverRec()
    leftover_acc = np.ones((2, 2), dtype=np.float32)
    ten_ms = max(2048, int(fs * 0.01))
    field = int(fs * 0.005)

    try:
        eng.state.mode = "LOCK"
        eng.state.lock_target = 5800e6
        eng.state.auto = True
        eng.state.auto_until = time.time() - 1.0
        eng._start_reader(5800e6, fs, 0.5)
        leftover_th = eng._reader_thread
        dump = eng._ring
        ev = eng._reader_stop
        assert leftover_th is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert dump.filled >= field
        assert src.opened is True
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert leftover.stop_calls == 0
        assert leftover.start_calls == 0
        assert src.retune_calls == 1
        assert src.sample_rate == fs
        assert abs(src.sample_rate - fs) <= 1.0
        assert eng._lock_tuned == 5800e6
        eng._acc = leftover_acc
        eng._afc = 1e6
        eng._rec = leftover
        eng._do_lock()
        assert eng.state.mode == "SWEEP"
        assert eng.state.lock_target is None
        assert eng.state.auto is False
        assert eng._acc is None
        assert eng._afc == 0.0
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover_th.join_calls != []
        assert leftover_th.started == 1
        assert ev.is_set()
        assert eng._reader_stop is ev
        leftover_state = eng._lock_state
        leftover_dec = eng._lock_dec
        assert leftover_state is not None
        assert leftover_dec is not None
        assert leftover_dec != 0
        assert eng._lock_tuned == 5800e6
        assert eng._lock_n == 1
        assert eng._rec is leftover
        assert leftover.stop_calls == 0
        assert leftover.start_calls == 0
        assert src.opened is True
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.retune_calls == 1
        plan = _one_hop_plan(eng)
        assert plan == [5810e6]
        need = int(eng.cfg["scan"]["fft_size"]) * int(eng.cfg["scan"]["averages"])
        start_reader_calls = []
        stop_reader_calls = []
        thread_ctors_after: list = []
        thread_starts_after: list = []
        event_ctors_after: list = []
        ring_ctors_after: list = []
        decode_state_ctors_after: list = []
        ring_ctors_during_grab: list[int] = []
        decode_state_ctors_during_grab: list[int] = []
        lock_state_after_grab: list = []
        lock_dec_after_grab: list = []
        rec_after_grab: list = []
        ring_after_grab: list = []
        stop_after_grab: list = []
        joins_before = list(leftover_th.join_calls)
        orig_start_reader = eng._start_reader
        orig_stop_reader = eng._stop_reader
        orig_grab = eng._grab

        class _AfterThread(_CapturingThread):
            def __init__(self, *a, **k):
                thread_ctors_after.append(self)
                super().__init__(*a, **k)

            def start(self):
                thread_starts_after.append(self)
                return super().start()

        class _AfterEvent(_OrigEvent):
            def __init__(self):
                event_ctors_after.append(self)
                super().__init__()

        class _AfterRing(_OrigRing):
            def __init__(self, *a, **k):
                ring_ctors_after.append(self)
                super().__init__(*a, **k)

        class _AfterDecodeState(_OrigDecodeState):
            def __init__(self, *a, **k):
                decode_state_ctors_after.append(self)
                super().__init__(*a, **k)

        monkeypatch.setattr("fpvscan.engine.threading.Thread", _AfterThread)
        monkeypatch.setattr("fpvscan.engine.threading.Event", _AfterEvent)
        monkeypatch.setattr("fpvscan.engine.IQRingBuffer", _AfterRing)
        monkeypatch.setattr("fpvscan.engine.cvbs.DecodeState", _AfterDecodeState)

        def _start_reader(*a, **k):
            start_reader_calls.append((a, k))
            return orig_start_reader(*a, **k)

        def _stop_reader(*a, **k):
            stop_reader_calls.append((a, k))
            return orig_stop_reader(*a, **k)

        def _grab(*a, **k):
            before = len(ring_ctors_after)
            before_ds = len(decode_state_ctors_after)
            out = orig_grab(*a, **k)
            ring_ctors_during_grab.append(len(ring_ctors_after) - before)
            decode_state_ctors_during_grab.append(
                len(decode_state_ctors_after) - before_ds)
            rec_after_grab.append(eng._rec)
            ring_after_grab.append(eng._ring)
            lock_state_after_grab.append(eng._lock_state)
            lock_dec_after_grab.append(eng._lock_dec)
            stop_after_grab.append(eng._reader_stop)
            return out

        eng._start_reader = _start_reader
        eng._stop_reader = _stop_reader
        eng._grab = _grab
        try:
            eng._do_sweep()
            assert lock_dec_after_grab == [leftover_dec]
            assert decode_state_ctors_during_grab == [0]
            assert ring_ctors_during_grab == [0]
            assert decode_state_ctors_after == []
            assert ring_ctors_after == []
            assert event_ctors_after == []
            assert thread_ctors_after == []
            assert thread_starts_after == []
            assert leftover_th.started == 1
            assert rec_after_grab == [leftover]
            assert ring_after_grab == [None]
            assert lock_state_after_grab == [leftover_state]
            assert stop_after_grab == [ev]
            assert start_reader_calls == []
            assert stop_reader_calls == []
            assert leftover_th.join_calls == joins_before
            assert eng._reader_stop is ev
            assert ev.is_set()
            assert leftover.start_calls == 0
            assert leftover.stop_calls == 0
            assert eng._rec is leftover
            assert eng.state.mode == "SWEEP"
            assert eng.state.lock_target is None
            assert eng.state.auto is False
            assert eng._acc is None
            assert eng._afc == 0.0
            assert eng._reader_thread is None
            assert eng._ring is None
            assert eng._lock_state is leftover_state
            assert eng._lock_dec is leftover_dec
            assert eng._lock_dec is not None
            assert eng._sweep_i == 1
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
            assert src.retune_calls == 2
            assert src.retune_hz == [5800e6, 5810e6]
            assert src.retune_n == [ten_ms, need]
            assert src._fc == 5810e6
            assert eng._lock_tuned is None
            assert eng._lock_n == 1
            assert eng._reader_err is None
            assert not eng._stop.is_set()
            texts = _notice_texts(eng)
            assert all("leftover-lock.mp4" not in t for t in texts)
            assert all("спершу стань на канал" not in t for t in texts)
            assert all("запис:" not in t for t in texts)
        finally:
            eng._start_reader = orig_start_reader
            eng._stop_reader = orig_stop_reader
            eng._grab = orig_grab
    finally:
        eng._stop_reader()
        assert leftover.start_calls == 0
        assert leftover.stop_calls == 0
        assert eng._rec is leftover
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.opened is True
        assert src.retune_calls == 2
