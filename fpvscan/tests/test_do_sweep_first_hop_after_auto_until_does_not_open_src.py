"""First sweep hop after timed auto-peek expiry must not reopen USB."""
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


def test_do_sweep_first_hop_after_auto_until_does_not_open_src(monkeypatch):
    """#50 `_run` *does* `src.open()` once at start, then
    `set_sample_rate` / `set_gain`. Sweep command already
    pins `_handle_command("sweep")` `_stop_reader` then
    `_rec_stop` with no `src.open`. Lock / rec_stop /
    USB-err / 1 Hz / want-changed / ring-None / AFC
    lim>0 / AFC lim<=0 / auto-until / first-hop no-close
    already pin no `src.close`. #134 later hop already
    pins no open on a *cold* SWEEP (`_lock_n==0`,
    `_lock_tuned is None`, no leftover auto-until).
    The missing half: `_do_sweep` first hop after
    timed auto-peek expiry (mode already SWEEP,
    leftover handle still live, leftover `_ring is
    None`, leftover `_lock_tuned==5800e6`, leftover
    `_lock_n==1`) *does* `_grab` / `retune_and_read`,
    but must not `src.open` at the top of `_do_sweep`.
    A leftover `self.src.open()` gated on leftover
    `lock_target is None` / leftover auto-until /
    leftover `_ring is None` / leftover `_lock_n==1`
    (copy-paste from `_run`) would pass auto-until's
    `_do_lock` close tests, Sweep-click, and #134
    later-hop no-open which starts `_lock_n==0` /
    `_lock_tuned is None`, and still reopen USB
    while the hop dumps — FPGA/NIOS reset races
    `_grab` while the hop still looks primed
    (`retune_calls==2`, `_lock_n==1`, `_fc` already
    the hop). Direct `_do_lock` auto-until Sweep
    then `_do_sweep` on a one-point 5.8 GHz plan +
    leftover recording. Src fs already matches
    `scan.sample_rate` so the 1 Hz restart does not
    fire. Occupancy / decode stay out (zeros, no
    inspect). Freeze the IQ thread. Wrap `open` so
    leftover-instead-of-grab cannot hang. Wrap
    `_rec_stop` so leftover-instead-of-open is
    visible. Wrap `_stop_reader` so leftover-instead-
    of-join is visible (auto-until already joined;
    `_do_sweep` must not open if it calls a no-op
    `_stop_reader` while `_ring is None`). Auto-until
    *does* wipe `_acc` / `_afc` before join — Sweep
    command does not (#22), so a leftover open gated
    on `_acc is None` at `_do_sweep` start would pass
    Sweep-click. Auto-peek leaving recordings is
    draft #20 and is not pinned after join. `_run`
    *does* `src.open` once at start so do not pin the
    inverse. First hop *does* `retune_and_read` and
    is not the inverse of later-hop's cold SWEEP
    open pin. Did not pin join timeout=2 (#10). File
    pacing (#102) is not pinned. Engine.stop() vs
    ffmpeg finalize (#109) is not pinned. Did not pin
    leftover `_reader_err` after Sweep (#84).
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
        assert src.opened is True
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.retune_calls == 1
        plan = _one_hop_plan(eng)
        assert plan == [5810e6]
        need = int(eng.cfg["scan"]["fft_size"]) * int(eng.cfg["scan"]["averages"])
        open_calls_wrap = []
        rec_stop_calls = []
        opened_after_stop: list[bool] = []
        open_during_join: list[int] = []
        opened_after_join: list[bool] = []
        rec_after_join: list = []
        orig_open = src.open
        orig_rec_stop = eng._rec_stop
        orig_stop_reader = eng._stop_reader

        def _open(*a, **k):
            open_calls_wrap.append((a, k))
            eng._stop.set()
            return orig_open(*a, **k)

        def _rec_stop(*a, **k):
            rec_stop_calls.append((a, k))
            orig_rec_stop(*a, **k)
            opened_after_stop.append(src.opened)

        def _stop_reader(*a, **k):
            before = len(open_calls_wrap)
            orig_stop_reader(*a, **k)
            open_during_join.append(len(open_calls_wrap) - before)
            opened_after_join.append(src.opened)
            rec_after_join.append(eng._rec)

        src.open = _open
        eng._rec_stop = _rec_stop
        eng._stop_reader = _stop_reader
        try:
            eng._do_sweep()
            assert open_calls_wrap == []
            assert all(c == 0 for c in open_during_join)
            assert all(opened_after_join)
            if rec_stop_calls:
                assert opened_after_stop == [True]
            assert rec_stop_calls == []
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
            assert all("спершу стань на канал" not in t for t in texts)
            assert all("запис:" not in t for t in texts)
        finally:
            src.open = orig_open
            eng._rec_stop = orig_rec_stop
            eng._stop_reader = orig_stop_reader
    finally:
        eng._stop_reader()
        assert leftover.start_calls == 0
        assert leftover.stop_calls == 0
        assert src.close_calls == 0
        assert src.open_calls == 1
        assert src.opened is True
        assert src.retune_calls == 2
