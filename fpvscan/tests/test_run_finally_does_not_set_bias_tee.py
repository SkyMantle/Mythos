"""Engine teardown must close the handle without toggling bias-tee."""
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


def test_run_finally_does_not_set_bias_tee(monkeypatch):
    """#50 `_run` *does* `set_bias_tee` then `_apply_bias_tee_gain`
    after open. The `bias_tee` command *does* both on a click.
    #27 toggling the tee during a live `sync_rx` is the USB
    race. #126 `finally` does not hop LO/clock before
    `src.close()`. #121 `_stop_reader` does not `set_bias_tee`.
    The missing half: `_run` `finally` itself must not
    `src.set_bias_tee`. Process stop is stop-then-close, not a
    leftover 4.5 V rail rewrite on a handle that is about to
    vanish. A leftover `self.src.set_bias_tee(self.cfg["sdr"].get(
    "bias_tee", False))` (copy-paste from `_run`; helpers omit
    the key so default False) in `finally` drops the LNA on
    every process stop while VGA is still the compensated 15
    dB — SNR collapses, or the rail races an orphan still in
    `sync_rx` (#27 ERR_IO / NIOS). A leftover
    `set_bias_tee(True)` raises 4.5 V on a teardown the
    operator did not ask for. The teardown still looks live
    (`close` happened, thread is None). Direct `_run` with
    `_stop` already set so the loop never starts a reader;
    re-plant leftover tee ON after the after-open apply so
    `finally` is the only remaining owner. Occupancy / decode
    stay out. Freeze the IQ thread. Wrap `retune_and_read` so
    a leftover dump cannot hang `finally`. Did not pin join
    timeout=2 (#10). File pacing (#102) is not pinned.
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
    startup_bias_calls: list[int] = []

    def _retune(hz, n):
        eng._reader_stop.set()
        return orig_retune(hz, n)

    def _apply(on):
        orig_apply(on)
        if not startup_bias_calls:
            src.gain = 15.0
            src.bias = True
            startup_bias_calls.append(src.set_bias_tee_calls)

    src.retune_and_read = _retune
    eng._apply_bias_tee_gain = _apply
    eng._stop.set()
    t0 = time.perf_counter()
    eng._run()
    assert time.perf_counter() - t0 < 2.0
    assert startup_bias_calls == [1]
    assert src.close_calls == 1
    assert src.opened is False
    assert src.set_bias_tee_calls == 1
    assert src.set_bias_tee_on == [False]
    assert src.bias is True
    assert src.bias is not False
    assert src.gain == 15.0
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
