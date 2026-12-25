"""First sweep hop after timed auto-peek expiry must not start ffmpeg."""
from __future__ import annotations

import time
from queue import Empty

import numpy as np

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
    """LOCK ffmpeg session auto-until Sweep must keep through the next hop."""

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


def test_do_sweep_first_hop_after_auto_until_does_not_rec_start(monkeypatch):
    """#14 `rec_start` command *does* `_rec_start()`.
    `_rec_start` *does* require LOCK so do not pin a
    successful start. Sweep command does not rec_start.
    #50 `_run` `finally` *does* `_rec_stop()` after
    `_stop_reader` and before `src.close`. #137 later
    hop already pins no `_rec_start` on a *cold* SWEEP
    (`_lock_n==0`, `_lock_tuned is None`, no leftover
    auto-until). #154 first hop already pins no
    `_rec_stop`. Lock / rec_stop / USB-err / 1 Hz /
    want-changed / ring-None / AFC lim>0 / AFC lim<=0
    / auto-until / first-hop no-close / first-hop
    no-open / first-hop no-rec-stop already pin no
    `src.close` / `src.open` / `_rec_stop`. The
    missing half: `_do_sweep` first hop after timed
    auto-peek expiry (mode already SWEEP, leftover rec
    still live so `_rec_start` silent-returns and
    would pass the rec_stop suite, leftover handle
    still live, leftover `_ring is None`, leftover
    `_lock_tuned==5800e6`, leftover `_lock_n==1`)
    *does* `_grab` / `retune_and_read`, but must not
    `_rec_start` at the top of `_do_sweep`. A leftover
    `self._rec_start()` gated on leftover rec live /
    leftover `lock_target is None` / leftover
    auto-until / leftover `_ring is None` / leftover
    `_lock_n==1` (copy-paste from the rec_start
    command) would pass Sweep-click, which never
    enters `_do_sweep`, and still look primed
    (`retune_calls==2`, `_lock_n==1`, `_fc` already
    the hop) while Engine `_rec_start` ran against a
    live roll (silent return) or, if gated off rec
    live, would spawn ffmpeg on the next hop dump.
    Direct `_do_lock` auto-until Sweep then
    `_do_sweep` on a one-point 5.8 GHz plan + leftover
    recording. Src fs already matches
    `scan.sample_rate` so the 1 Hz restart does not
    fire. Occupancy / decode stay out (zeros, no
    inspect). Freeze the IQ thread. Wrap `_rec_start`
    so leftover-instead-of-grab is visible
    (`rec_start_calls == []`) and cannot hang. Wrap
    `_stop_reader` so leftover-instead-of-join is
    visible (auto-until already joined; `_do_sweep`
    must not rec_start if it calls a no-op
    `_stop_reader` while `_ring is None`). Auto-until
    *does* wipe `_acc` / `_afc` before join — Sweep
    command does not (#22), so a leftover rec_start
    gated on `_acc is None` at `_do_sweep` start
    would pass Sweep-click. Auto-peek leaving
    recordings is draft #20 and is not pinned after
    join. First hop *does* `retune_and_read`. Did not
    pin join timeout=2 (#10). File pacing (#102) is
    not pinned. Engine.stop() vs ffmpeg finalize
    (#109) is not pinned. Did not pin leftover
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
        rec_start_calls = []
        rec_start_during_join: list[int] = []
        rec_after_join: list = []
        orig_rec_start = eng._rec_start
        orig_stop_reader = eng._stop_reader

        def _rec_start(*a, **k):
            rec_start_calls.append((a, k))
            eng._stop.set()
            # Do not call orig: leftover start silent-returns
            # (rec live) or emits «спершу стань на канал»
            # (SWEEP). Either way the hop still looks primed.

        def _stop_reader(*a, **k):
            before = len(rec_start_calls)
            orig_stop_reader(*a, **k)
            rec_start_during_join.append(len(rec_start_calls) - before)
            rec_after_join.append(eng._rec)

        eng._rec_start = _rec_start
        eng._stop_reader = _stop_reader
        try:
            eng._do_sweep()
            assert rec_start_calls == []
            assert all(c == 0 for c in rec_start_during_join)
            assert all(r is leftover for r in rec_after_join)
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
            eng._rec_start = orig_rec_start
            eng._stop_reader = orig_stop_reader
    finally:
        eng._stop_reader()
        assert leftover.start_calls == 0
        assert leftover.stop_calls == 0
        assert eng._rec is leftover
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.opened is True
        assert src.retune_calls == 2
