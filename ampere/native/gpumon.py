"""GPU clock and load while a request generates, read from the engine GPU's sysfs (amdgpu; silent elsewhere).

pp_dpm_sclk / pp_dpm_mclk mark the current clock with '*'; gpu_busy_percent is the firmware's load figure. A few
reads a second, on a background thread, while generating only: enough to tell a GPU held at low clocks (power
profile, thermal or power limit) from a slow kernel.
"""
import os, re, threading

_MHZ = re.compile(r"(\d+)\s*mhz", re.I)


def _current_mhz(path):
    try:
        with open(path) as f:
            for line in f:
                if line.rstrip().endswith("*"):
                    m = _MHZ.search(line)
                    return int(m.group(1)) if m else None
    except OSError:
        pass
    return None


def _int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _summarize(samples):
    sc = [s[0] for s in samples if s[0]]
    mc = [s[1] for s in samples if s[1]]
    bz = [s[2] for s in samples if s[2] is not None]
    if not sc:
        return None
    return {"samples": len(sc), "sclk_avg": sum(sc) / len(sc), "sclk_min": min(sc), "sclk_max": max(sc),
            "mclk_avg": sum(mc) / len(mc) if mc else None, "mclk_min": min(mc) if mc else None,
            "busy_avg": sum(bz) / len(bz) if bz else None}


class GpuMonitor:
    def __init__(self, pci_bus_id, period=0.25):
        self.dir = f"/sys/bus/pci/devices/{pci_bus_id.lower()}" if pci_bus_id else None
        self.ok = bool(self.dir) and os.path.exists(self.dir + "/pp_dpm_sclk")
        self.period = period
        self._ev = self._th = None
        self._lock = threading.Lock()
        self._refs = 0
        self.samples = []

    def start(self):
        if not self.ok:
            return
        self.stop()
        self.samples = samples = []
        ev = self._ev = threading.Event()
        d = self.dir

        def run():
            while not ev.wait(self.period):
                samples.append((_current_mhz(d + "/pp_dpm_sclk"), _current_mhz(d + "/pp_dpm_mclk"), _int(d + "/gpu_busy_percent")))

        self._th = threading.Thread(target=run, name="gpumon", daemon=True)
        self._th.start()

    def stop(self):
        """summary of the samples since start(), or None"""
        if self._ev is None:
            return None
        self._ev.set(); self._th.join(timeout=2.0)
        self._ev = self._th = None
        return _summarize(self.samples)

    def acquire(self):
        """refcounted start for concurrent users; returns the sample index to pass to release()"""
        if not self.ok:
            return 0
        with self._lock:
            if self._refs == 0:
                self.start()
            self._refs += 1
            return len(self.samples)

    def release(self, since=0):
        """summary of samples taken since acquire(), stopping the thread when the last user releases"""
        if not self.ok:
            return None
        with self._lock:
            if self._refs <= 0:
                return None
            snap = list(self.samples[since:])
            self._refs -= 1
            if self._refs == 0:
                self.stop()
            return _summarize(snap)
