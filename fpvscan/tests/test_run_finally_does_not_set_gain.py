"""Engine teardown must close the handle without rewriting VGA gain."""
from __future__ import annotations

import time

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
        self.set_gain_db: list[float] = []
        self.set_bias_tee_calls = 0
        self.set_bias_tee_on: list[bool] = []
        self.close_calls = 0
        self.set_center_freq_calls = 0

    def set_gain(self, db):
        self.set_gain_calls += 1
        self.set_gain_db.append(float(db))
        super().set_gain(db)

    def set_bias_tee(self, on):
        self.set_bias_tee_calls += 1
        self.set_bias_tee_on.append(bool(on))
        return super().set_bias_tee(on)

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        super().set_center_freq(hz)

    def close(self):
        self.close_calls += 1
        super().close()


def test_run_finally_does_not_set_gain(monkeypatch):
    """#50 `_run` *does* `set_gain(gain_db)` once after open,
    then `_apply_bias_tee_gain` (helpers omit `sdr.bias_tee` so
    default False → YAML 30 with no LNA offset). The `bias_tee`
    command *does* both on a click. #126 `finally` does not hop
    LO/clock before `src.close()`. #121 `_stop_reader` does not
    `set_gain`. The missing half: `_run` `finally` itself must
    not `src.set_gain`. Process stop is stop-then-close, not a
    leftover VGA rewrite on a handle that is about to vanish.
    A leftover `self.src.set_gain(self.cfg["sdr"]["gain_db"])`
    or `_apply_bias_tee_gain(False)` (copy-paste from `_run`
    after open) in `finally` rewrites compensated 15 → 30 while
    the LNA is still on — ADC clips on the next start, or races
    an orphan still in `sync_rx` (#27 ERR_IO / NIOS). The
    teardown still looks live (`close` happened, thread is
    None). Direct `_run` with `_stop` already set so the loop
    never starts a reader; re-plant leftover compensated VGA
    after the after-open apply so `finally` is the only remaining
    owner. Occupancy / decode stay out. Freeze the IQ thread.
    Wrap `retune_and_read` so a leftover dump cannot hang
    `finally`. Did not pin join timeout=2 (#10). File pacing
    (#102) is not pinned.
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=10e6)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5, idle_ms=0)
    orig_retune = src.retune_and_read
    orig_apply = eng._apply_bias_tee_gain
    startup_gain_calls: list[int] = []

    def _retune(hz, n):
        eng._reader_stop.set()
        return orig_retune(hz, n)

    def _apply(on):
        orig_apply(on)
        if not startup_gain_calls:
            src.gain = 15.0
            src.bias = True
            startup_gain_calls.append(src.set_gain_calls)

    src.retune_and_read = _retune
    eng._apply_bias_tee_gain = _apply
    eng._stop.set()
    t0 = time.perf_counter()
    eng._run()
    assert time.perf_counter() - t0 < 2.0
    assert startup_gain_calls == [2]
    assert src.close_calls == 1
    assert src.opened is False
    assert src.set_gain_calls == 2
    assert src.set_gain_db == [30.0, 30.0]
    assert src.gain == 15.0
    assert src.gain != 30.0
    assert src.bias is True
    assert src.set_sample_rate_calls == 1
    assert src.sample_rate == fs
    assert src.retune_calls == 0
    assert src.set_center_freq_calls == 0
    assert src._fc == 1280e6
    assert eng._reader_thread is None
    assert eng._ring is None
    assert eng._lock_n == 0
    assert eng._reader_err is None
    assert eng._lock_tuned is None
