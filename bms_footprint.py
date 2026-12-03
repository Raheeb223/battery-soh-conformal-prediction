"""
Computational footprint of the interval for a battery-management system (round 10).

deployability_benchmark.py measured the predictor (parameters, checkpoint size, single-thread CPU latency).
This script measures what the method adds on top of any predictor, and the predictor's operation count and
memory, on the same desktop CPU restricted to one thread. It is NOT a measurement on embedded hardware
(no Raspberry Pi, STM32, or ESP32 was available); the operation and byte counts are what such a port would
have to fit.

Measured:
  start     : the label-free start of a new cell (roughness of its first 20-value window, then
              margin * exp(a + b log nu)); plain Python floats, no numpy, as a controller would run it;
  update    : one step of the online update (Eq. track) with the error-scaled step: the step uses the
              largest error of the last W = 100 forecasts (ring buffer), plain Python; also with a late
              outcome (lag 1 + d, outcome queue of length d) for d = 25;
  state     : bytes per cell for the update (q, ring buffer of W float32 errors, its index, lag queue);
  predictor : multiply-accumulates and FLOPs of one forward pass of the full model (torch FlopCounterMode),
              float32 weight bytes, single-thread latency of one pass and of the 30-pass MC-Dropout mean
              (re-measured here), and the peak working set of this process after the model is loaded and
              run (Windows GetProcessMemoryInfo).

Output: outputs/bms_footprint.json
Run:    python bms_footprint.py     (CPU)
"""
import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import platform
import random
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

import config
from model import build_model, mc_dropout_predict
from online_calibration import ALPHA, ETA, W

O = config.OUTPUT_DIR
REPS = 200_000


def peak_working_set_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    gcp = ctypes.windll.kernel32.GetCurrentProcess
    gcp.restype = wt.HANDLE
    gpmi = ctypes.windll.psapi.GetProcessMemoryInfo
    gpmi.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
    gpmi.restype = wt.BOOL
    if not gpmi(gcp(), ctypes.byref(c), c.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return c.PeakWorkingSetSize / 2 ** 20, c.WorkingSetSize / 2 ** 20


class Cell:
    """The per-cell state a controller keeps: half-width, ring buffer of the last W errors, lag queue."""
    __slots__ = ("q", "buf", "i", "queue")

    def __init__(self, q0, lag=0):
        self.q, self.buf, self.i, self.queue = q0, [0.0] * W, 0, [None] * lag

    def update(self, err, scale=1.0):
        if self.queue:
            self.queue.append(err)
            err = self.queue.pop(0)
            if err is None:
                return self.q
        self.buf[self.i] = err
        self.i = (self.i + 1) % W
        eta = ETA * max(self.buf) / scale
        self.q = max(0.0, self.q + eta * ((err > self.q) - ALPHA))
        return self.q


def start(window, a, b, margin):
    nu = sum(abs(window[k + 1] - window[k]) for k in range(len(window) - 1)) / (len(window) - 1)
    return margin * math.exp(a + b * math.log(max(nu, 1e-9)))


def timed(f, n):
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t0) / n * 1e6   # microseconds


def main():
    torch.set_num_threads(1)
    rnd = random.Random(0)
    win = [1.0 - 0.001 * k + rnd.gauss(0, 0.002) for k in range(config.INPUT_WINDOW)]
    errs = [abs(rnd.gauss(0, 0.01)) for _ in range(REPS)]
    out = {"hardware": {"cpu": platform.processor(), "threads": 1, "python": platform.python_version(),
                        "torch": torch.__version__, "note": "desktop CPU, one thread; not an embedded device"}}
    out["start_us"] = timed(lambda: start(win, -2.0, 0.8, 1.5), 50_000)
    for name, lag, scale in (("update", 0, 1.0), ("update_late_d25", 25, 26.0)):
        c = Cell(0.01, lag)
        it = iter(errs)
        out[name + "_us"] = timed(lambda: c.update(next(it), scale), REPS)
    out["state_bytes_per_cell"] = {"q": 4, "ring_buffer_float32": 4 * W, "index": 2, "total_no_lag": 4 + 4 * W + 2,
                                   "lag_queue_float32_d25": 4 * 25}
    model = build_model("full").eval()
    x = torch.randn(1, config.INPUT_WINDOW, 1)
    # FlopCounterMode does not see the fused LSTM kernel, so LSTM multiply-accumulates are counted
    # analytically from each LSTM's actual input length: per step, direction and layer 4H(I + H)
    # (input and recurrent matmuls of the four gates); the other layers come from the counter.
    lens = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, n=n: lens.__setitem__(n, inp[0].shape[1]))
             for n, m in model.named_modules() if isinstance(m, torch.nn.LSTM)]
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(x)
    for h in hooks:
        h.remove()
    lstm_macs = 0
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.LSTM):
            dirs = 2 if m.bidirectional else 1
            for layer in range(m.num_layers):
                i = m.input_size if layer == 0 else m.hidden_size * dirs
                lstm_macs += lens[n] * dirs * 4 * m.hidden_size * (i + m.hidden_size)
    counted = int(fc.get_total_flops())
    flops = counted + 2 * lstm_macs
    n_par = sum(p.numel() for p in model.parameters())
    out["predictor"] = {"params": n_par, "weights_kb_float32": 4 * n_par / 1024, "flops_per_pass": flops,
                        "macs_per_pass": flops // 2,
                        "lstm_macs": lstm_macs, "lstm_seq_lens": lens, "other_flops_counted": counted,
                        "flop_counter_note": "LSTM matmuls counted analytically (4H(I+H) per step, direction, layer); "
                                             "other matmuls by torch FlopCounterMode; elementwise ops not counted"}
    with torch.no_grad():
        for _ in range(20):
            model(x)
        out["predictor"]["pass_ms"] = timed(lambda: model(x), 500) / 1000
        out["predictor"]["mc_mean_ms"] = timed(lambda: mc_dropout_predict(model, x), 50) / 1000
    peak, now = peak_working_set_mb()
    out["process_peak_working_set_mb"], out["process_working_set_mb"] = peak, now
    with open(os.path.join(O, "bms_footprint.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
