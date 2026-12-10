"""Hardware detection (sysfs/proc, nvidia-smi for NVIDIA; no GPU workload)."""
import glob, os, re, subprocess
from dataclasses import dataclass

@dataclass
class Hardware:
    gpu_name: str; vram_total_gib: float; vram_used_gib: float; ram_total_gib: float; ram_avail_gib: float
    cpu_threads: int; unified: bool; memlock_kib: int | None; drm_card: str; hipblaslt_tables: list[str]
    gtt_total_gib: float = 0.0   # GPU-addressable pinned system memory (amdgpu GTT); bounds the GPU-mode cold experts
    vendor: str = "amd"          # amd | nvidia
    gtt_used_gib: float = 0.0    # GTT in use now (desktop, other GPU apps); on an APU it comes out of the same RAM as MemAvailable
    gfx: str = ""                # e.g. gfx1151, when known (APUs only)

# AMD APUs (integrated GPU, memory shared with the CPU). Keyed by the graphics IP version from amdgpu's ip_discovery sysfs
# (die/*/GC/*/{major,minor,revision}); the PCI IDs are a fallback for kernels without ip_discovery. Discrete RDNA parts
# (GC 10.3.0/2/4/5, 11.0.0/2/3, 12.0.x) are deliberately absent. [unverified on hardware: from the amdgpu/ROCm target tables]
APU_GC = {(9, 1, 0): ("gfx902", "Raven"), (9, 2, 2): ("gfx909", "Raven2"), (9, 3, 0): ("gfx90c", "Renoir"),
          (10, 3, 1): ("gfx1033", "Van Gogh"), (10, 3, 3): ("gfx1035", "Rembrandt"), (10, 3, 6): ("gfx1036", "Raphael"),
          (10, 3, 7): ("gfx1037", "Mendocino"), (11, 0, 1): ("gfx1103", "Phoenix"), (11, 0, 4): ("gfx1103", "Phoenix2"),
          (11, 5, 0): ("gfx1150", "Strix Point"), (11, 5, 1): ("gfx1151", "Strix Halo"), (11, 5, 2): ("gfx1152", "Krackan Point"),
          (11, 5, 3): ("gfx1153", "Gorgon Point")}
APU_PCI = {0x1586: ("gfx1151", "Strix Halo"), 0x150e: ("gfx1150", "Strix Point"), 0x15bf: ("gfx1103", "Phoenix"),
           0x15c8: ("gfx1103", "Phoenix2"), 0x164e: ("gfx1036", "Raphael"), 0x1681: ("gfx1035", "Rembrandt")}

def _read(p):
    try:
        with open(p) as f: return f.read().strip()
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

def apu_of(device_dir):
    """(gfx, family) if the amdgpu device at device_dir is an APU, else None."""
    for m in glob.glob(device_dir + "/ip_discovery/die/*/GC/*/major"):
        d = os.path.dirname(m)
        try: v = tuple(int(_read(f"{d}/{k}")) for k in ("major", "minor", "revision"))
        except (TypeError, ValueError): continue
        return APU_GC.get(v)
    try: return APU_PCI.get(int(_read(device_dir + "/device") or "", 16))
    except ValueError: return None

def physical_cores():
    ids = set()
    for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
        ids.add((_read(d + "/physical_package_id"), _read(d + "/core_id")))
    return len(ids) or os.cpu_count() or 1

def detect(prefer_vendor="0x1002", sysfs="/sys") -> Hardware:
    """The GPU AMPERE runs on: the AMD dGPU with the most VRAM, else an NVIDIA GPU, else an AMD APU (unified memory).
    On an APU, vram_* is the BIOS carve-out (not part of MemTotal) and gtt_* the share of system RAM the GPU may map.
    AMPERE_UNIFIED=1|0 overrides the APU classification of the AMD cards (if the tables above are wrong for a chip)."""
    force = os.environ.get("AMPERE_UNIFIED")
    cards = []   # (is_apu, vram_total, card, vram_used, gtt_total, gtt_used, gfx, family)
    for c in sorted(glob.glob(sysfs + "/class/drm/card[0-9]")):
        d = c + "/device"
        tot = _read(d + "/mem_info_vram_total")
        if _read(d + "/vendor") != prefer_vendor or not tot: continue
        apu = apu_of(d)
        is_apu = apu is not None if force not in ("0", "1") else force == "1"
        cards.append((is_apu, int(tot), c, int(_read(d + "/mem_info_vram_used") or 0), int(_read(d + "/mem_info_gtt_total") or 0),
                      int(_read(d + "/mem_info_gtt_used") or 0), *(apu or ("", "APU"))))
    dgpus = [x for x in cards if not x[0]]
    best = max(dgpus, key=lambda x: x[1]) if dgpus else None
    nv = None if best or sysfs != "/sys" else _nvidia()
    if not best and not nv and cards: best = max(cards, key=lambda x: x[1])
    is_apu, tot, card, used, gtt, gtt_used, gfx, family = best if best else (False, 0, "", 0, 0, 0, "", "")
    mem = dict(re.findall(r"(\w+):\s+(\d+) kB", _read("/proc/meminfo") or ""))
    lim = [l for l in (_read("/proc/self/limits") or "").splitlines() if l.startswith("Max locked memory")]
    ml = None
    if lim:
        v = lim[0].split()[3]; ml = None if v == "unlimited" else int(v) // 1024
    tables = glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1200*") + glob.glob("/opt/rocm/lib/hipblaslt/library/*gfx1151*")
    name = f"AMD {family} iGPU{' (' + gfx + ')' if gfx else ''} (drm {os.path.basename(card)}, unified memory)" if is_apu \
        else "AMD GPU (drm %s)" % os.path.basename(card)
    vendor, tot, used = "amd", tot / 2**30, used / 2**30
    if nv: (name, tot, used), vendor = nv, "nvidia"
    return Hardware(name, tot, used,
                    int(mem.get("MemTotal", 0)) / 2**20, int(mem.get("MemAvailable", 0)) / 2**20,
                    os.cpu_count() or 1, unified=is_apu, memlock_kib=ml, drm_card=card, hipblaslt_tables=tables[:3],
                    gtt_total_gib=gtt / 2**30, vendor=vendor, gtt_used_gib=gtt_used / 2**30, gfx=gfx)
