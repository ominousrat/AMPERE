"""Hardware detection (sysfs/proc, nvidia-smi for NVIDIA; no GPU workload)."""
import glob, os, re, subprocess
from dataclasses import dataclass

@dataclass
class Hardware:
    gpu_name: str; vram_total_gib: float; vram_used_gib: float; ram_total_gib: float; ram_avail_gib: float
    cpu_threads: int; unified: bool; memlock_kib: int | None; drm_card: str; hipblaslt_tables: list[str]
    gtt_total_gib: float = 0.0   # GPU-addressable pinned system memory (amdgpu GTT); bounds the GPU-mode cold experts
    vendor: str = "amd"          # amd | nvidia

def _read(p):
    try: return open(p).read().strip()
    except OSError: return None

def _nvidia():
    """(name, total GiB, used GiB) of the first NVIDIA GPU, None without a working driver."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15, check=True).stdout
        name, total, used = [x.strip() for x in out.splitlines()[0].split(",")]
        return name, int(total) / 1024, int(used) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None

def physical_cores():
    ids = set()
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
        ids.add((_read(d + "/physical_package_id"), _read(d + "/core_id")))
    return len(ids) or os.cpu_count() or 1

def detect(prefer_vendor="0x1002") -> Hardware:
    best = None
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]")):
        d = c + "/device"
        tot = _read(d + "/mem_info_vram_total")
        if _read(d + "/vendor") == prefer_vendor and tot and (best is None or int(tot) > best[1]):
            best = (c, int(tot), int(_read(d + "/mem_info_vram_used") or 0), int(_read(d + "/mem_info_gtt_total") or 0))
    card, tot, used, gtt = best if best else ("", 0, 0, 0)
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", _read("/proc/meminfo") or ""))
    lim = [l for l in (_read("/proc/self/limits") or "").splitlines() if l.startswith("Max locked memory")]
    ml = None
    if lim:
        v = lim[0].split()[3]; ml = None if v == "unlimited" else int(v) // 1024
    tables = glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1200*") + glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1151*")
    name, vendor, tot, used = "AMD GPU (drm %s)" % os.path.basename(card), "amd", tot / 2**30, used / 2**30
    nv = None if best else _nvidia()
    if nv: (name, tot, used), vendor = nv, "nvidia"
    return Hardware(name, tot, used,
                    int(mem.get("MemTotal", 0)) / 2**20, int(mem.get("MemAvailable", 0)) / 2**20,
                    os.cpu_count() or 1, unified=False, memlock_kib=ml, drm_card=card, hipblaslt_tables=tables[:3],
                    gtt_total_gib=gtt / 2**30, vendor=vendor)
