"""LOCK stop-reader must drop the ring without a bare LO hop."""
from __future__ import annotations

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
        self.set_center_freq_calls = 0
        self.set_center_freq_hz: list[float] = []

    def set_center_freq(self, hz):
        self.set_center_freq_calls += 1
        self.set_center_freq_hz.append(float(hz))
        super().set_center_freq(hz)


def test_stop_reader_does_not_set_center_freq(monkeypatch):
    """#101 / #119 `_start_reader` *does* hop via settled
    `retune_and_read` and does not `src.set_center_freq`.
    BladeRF `retune_and_read` *internally* `set_center_freq`
    then dumps `settle_us`; engine-level MockSource sets `_fc`
    inside retune without calling the setter. #116 stop does
    not null `_lock_tuned`. #121 stop does not `set_gain` /
    `set_bias_tee`. #124 `_reader_loop` / `_do_lock` after
    stop do not `set_center_freq`. The missing half:
    `_stop_reader` itself must not `src.set_center_freq`.
    Teardown is Event + join + null ring, not the LO. Sweep
    command / peek-expiry / the >1 Hz fs restart (#2) call
    stop, then the next `_grab` / `_start_reader` on the same
    handle hops via settled dump. A leftover
    `self.src.set_center_freq(self._lock_tuned)` (copy-paste
    from `BladeRF.retune_and_read` / Sweep) during teardown
    hops the PLL without the settle dump while the orphan is
    still in `sync_rx` (#27 ERR_IO / NIOS), or parks the next
    Sweep hop on a leftover PLL write. The teardown still
    looks live (`thread is None`, ring is None). Direct
    `_stop_reader` after `_start_reader` + leftover LO at
    1.28 GHz; occupancy / decode stay out. Freeze the IQ
    thread. Did not pin join timeout=2 (#10).
    """
    monkeypatch.setattr("fpvscan.engine.threading.Thread", _CapturingThread)
    fs = 20e6
    src = _Src(fs=10e6)
    src._fc = 1280e6
    src.gain = 15.0
    src.bias = True
    eng = make_engine(src, capture_ms=80, ring_seconds=0.5)
    try:
        eng._start_reader(5800e6, fs, 0.5)
        leftover = eng._reader_thread
        dump = eng._ring
        ev = eng._reader_stop
        ten_ms = max(2048, int(fs * 0.01))
        assert leftover is not None
        assert dump is not None
        assert dump.filled == ten_ms
        assert src.set_center_freq_calls == 0
        assert src._fc == 5800e6
        assert src.retune_calls == 1
        src._fc = 1280e6
        assert eng._lock_tuned == 5800e6
        eng._stop_reader()
        assert src.set_center_freq_calls == 0
        assert src.set_center_freq_hz == []
        assert src._fc == 1280e6
        assert src.center_freq == 1280e6
        assert src.gain == 15.0
        assert src.bias is True
        assert eng._reader_thread is None
        assert eng._ring is None
        assert leftover.join_calls != []
        assert ev.is_set()
        assert src.retune_calls == 1
        assert src.set_sample_rate_calls == 0
        assert eng._lock_tuned == 5800e6
    finally:
        eng._stop_reader()
        assert src.set_center_freq_calls == 0
        assert src._fc == 1280e6
