#!/usr/bin/env python3
"""A/B decode benchmark that runs exactly what `ampere run` runs (flags and env from the planner), with repetitions.

  python3 -m ampere.bench.ab [--model M] [--label L] [--reps 2] [--prompts chat|edit] [--n 256] [--ctx 32768]
                             [--cache MiB] [--env K=V ...] [--extra "flags"] [--pp] [--no-mtp] [--spec-ngram ...]

- The hot-expert map is loaded from a frozen snapshot (bench/snap-<model>-hot.bin, copied once from the user's state
  file) and never dumped, so runs do not change each other's starting point or the user's state.
- Every prompt runs --reps times with fixed seeds, so two configs that produce the same tokens are compared pairwise.
- Records the VRAM and GTT peaks (sysfs, sampled every 0.2 s) for the reserve/GTT checks.
- --pp adds a long-prompt prefill measurement (about 6k tokens of repo source).
- --users N plans N server slots and keeps N requests in flight (max(prompts, 2N) per rep, prompts cycled); tg_ts/tg_last stay per
  request, agg_ts is the total generated tokens over wall time (what N users get together), latency_s the mean time per request.
- --plain runs the same command line on unpatched llama.cpp at the same pin (build/<backend>-plain, `./ampere.sh build
  vulkan-plain`), without AMPERE's engine env vars (they do nothing there): the "plain llama.cpp" arm of a comparison.
  Only meaningful where the plan uses no patch-only feature, i.e. unified mode on an APU (no -cmoe expert cache).
Results: one JSON line per run in bench/ab.jsonl.
"""
import argparse, hashlib, json, os, pathlib, shutil, signal, statistics, subprocess, sys, threading, time, urllib.request
from ampere.hw.detect import detect
from ampere.profiles.registry import read_gguf_kv, resolve
from ampere.planner.plan import make_plan, UserConfig, state_file, default_vram_reserve, default_backend, DEVICES
from ampere.hw.detect import physical_cores, _nvidia
from ampere.splits import resolve_split
from ampere.bench.mtp import PROMPTS as CHAT
from ampere.bench import tasks

ROOT = pathlib.Path(__file__).resolve().parents[2]; PORT = 18084
DEFAULT_MODEL = "/home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

def req(path, body=None, timeout=900):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))

class Peaks(threading.Thread):
    def __init__(self, card):
        super().__init__(daemon=True); self.card, self.vram, self.gtt, self.stop = card, 0, 0, False; self.avail_min = float("inf")
    def run(self):
        d = self.card + "/device/"
        while not self.stop:
            if not self.card:
                nv = _nvidia(); self.vram = max(self.vram, int(nv[2] * 2**30) if nv else 0)
            else:
              try:
                self.vram = max(self.vram, int(open(d + "mem_info_vram_used").read())); self.gtt = max(self.gtt, int(open(d + "mem_info_gtt_used").read()))
              except OSError: pass
            try:
                for l in open("/proc/meminfo"):
                    if l.startswith("MemAvailable:"): self.avail_min = min(self.avail_min, int(l.split()[1]) * 1024)
            except OSError: pass
            time.sleep(0.2)

def pp_prompt():
    src = "".join(p.read_text() for p in sorted((ROOT/"ampere").rglob("*.py")))
    src += (ROOT/"docs/ARCHITECTURE.md").read_text()
    return f"```\n{src[:24000]}\n```\nSummarize the code above in one sentence."

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default=os.environ.get("AMPERE_BENCH_MODEL", DEFAULT_MODEL)); a.add_argument("--label", default="")
    a.add_argument("--reps", type=int, default=2); a.add_argument("--prompts", default="chat", choices=tasks.KINDS, help="task type, see ampere/bench/tasks.py"); a.add_argument("--n", type=int, default=256)
    a.add_argument("--ctx", type=int, default=32768); a.add_argument("--cache", type=int); a.add_argument("--env", nargs="*", default=[])
    a.add_argument("--extra", default=""); a.add_argument("--pp", action="store_true"); a.add_argument("--no-mtp", action="store_true")
    a.add_argument("--spec-ngram", default=None, help="default: the profile's"); a.add_argument("--mtp-depth", type=int, default=2); a.add_argument("--temp", type=float, default=0.7); a.add_argument("--ubatch", type=int, default=0)
    a.add_argument("--no-decode", action="store_true", help="only the --pp measurement")
    a.add_argument("--backend", default=None, choices=["vulkan", "cuda", "hip"])
    a.add_argument("--dflash2", action="store_true", help="DFlash2 drafts instead of MTP")
    a.add_argument("--dflash2-n-max", type=int, default=0, help="DFlash2 draft tokens per step (profile default 4)")
    a.add_argument("--plain", action="store_true", help="unpatched llama.cpp at the pin, same flags (build/<backend>-plain)")
    a.add_argument("--no-unified", action="store_true", help="on an APU: the dGPU plan (-cmoe + expert cache)")
    a.add_argument("--ngram", default="auto", choices=["auto", "vram", "ram", "ssd"]); a.add_argument("--experts", default="auto", choices=["auto", "vram", "ram", "ssd"])
    a.add_argument("--force-ngram", action="store_true"); a.add_argument("--force-experts", action="store_true")
    a.add_argument("--users", type=int, default=1, help="server slots; prompts are sent this many at a time")
    o = a.parse_args()
    o.model = resolve_split(o.model)

    for _ in range(60):   # the previous run's server may still be exiting
        if subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True).returncode != 0: break
        time.sleep(1)
    else: sys.exit("a llama-server is already running")
    prof = resolve(read_gguf_kv(o.model)); hw = detect()
    o.spec_ngram = o.spec_ngram or prof.get("spec", {}).get("ngram_default", "off")
    o.backend = o.backend or default_backend(hw)
    draft = None
    if o.dflash2:
        from ampere.dflash2 import find_draft
        draft = find_draft(prof, o.model) or sys.exit("no DFlash2 draft: run ./ampere.sh dflash2")
        o.no_mtp = True
    plan = make_plan(prof, hw, UserConfig(dflash2=draft, backend=o.backend, threads=min(6, physical_cores()), vram_reserve_gib=default_vram_reserve(hw), ctx=o.ctx, unified=not o.no_unified, mtp=not o.no_mtp, mtp_depth=o.mtp_depth, spec_ngram=o.spec_ngram, ubatch=o.ubatch,
        ngram_mode=o.ngram, experts_mode=o.experts, ngram_force=o.force_ngram, experts_force=o.force_experts, users=o.users, dflash2_n_max=o.dflash2_n_max), o.model)
    flags = list(plan.flags); env = dict(os.environ, **plan.env)
    if o.cache is not None:
        if "--moe-cache-mib" not in flags: sys.exit("--cache: this plan has no expert cache (unified mode?)")
        flags[flags.index("--moe-cache-mib") + 1] = str(o.cache)
    if o.plain:
        if "-cmoe" in flags or "--moe-cache-mib" in flags or "LLAMA_MOE_CACHE_GPU" in plan.env:
            print("note: this plan uses the expert cache; plain llama.cpp runs it without AMPERE's GPU mode", file=sys.stderr)
        env = {k: v for k, v in env.items() if not k.startswith(("LLAMA_MOE_CACHE_", "LLAMA_MTP_DRAFT_VOCAB", "LLAMA_VK_HOSTW", "LLAMA_AMPERE_"))}
        plan.env = {}
    # frozen starting map, no dump
    env.pop("LLAMA_MOE_CACHE_DUMP", None)
    if "LLAMA_MOE_CACHE_GPU" in env:
        snap = ROOT/"bench"/("snap-" + os.path.basename(state_file("/", prof, o.model)))
        user = state_file(UserConfig().state_dir, prof, o.model)
        if not snap.exists() and os.path.exists(user): shutil.copy(user, snap)
        if snap.exists(): env["LLAMA_MOE_CACHE_LOAD"] = str(snap)
    if not o.plain: env.setdefault("LLAMA_MOE_CACHE_PROF", "1")   # prints the GPU-mode hit rate / promotions every 256 steps
    for kv in o.env:
        k, _, v = kv.partition("="); env[k] = v
    server = ROOT/f"build/{o.backend}{'-plain' if o.plain else ''}/bin/llama-server"
    if not server.exists(): sys.exit(f"{server} missing: ./ampere.sh build {o.backend}{'-plain' if o.plain else ''}")
    cmd = [str(server)] + flags + ["-dev", DEVICES[o.backend], "--reasoning", "off", "--port", str(PORT), "--no-webui"] + o.extra.split()
    (ROOT/"bench").mkdir(exist_ok=True)
    log = open(ROOT/"bench"/"ab-server.log", "w"); peaks = Peaks(hw.drm_card); peaks.start()
    s = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rec = {"engine": "plain" if o.plain else "ampere", "unified": bool(plan.unified), "gpu": hw.gpu_name, "plan_env": plan.env, "dflash2": o.dflash2, "dflash2_n_max": o.dflash2_n_max or None, "ubatch": o.ubatch or None, "backend": o.backend, "label": o.label, "model": os.path.basename(o.model), "ctx": o.ctx, "cache": flags[flags.index("--moe-cache-mib") + 1] if "--moe-cache-mib" in flags else None,
           "env": o.env, "extra": o.extra, "placement": plan.placement, "mtp": not o.no_mtp, "spec_ngram": o.spec_ngram, "users": o.users, "prompts": o.prompts, "reps": o.reps, "n": o.n, "temp": o.temp}
    try:
        t0 = time.time()
        while True:
            if s.poll() is not None: rec["error"] = f"exit {s.returncode}"; break
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                if time.time() - t0 > 900: rec["error"] = "load timeout"; break
                time.sleep(2)
        if "error" not in rec:
            rec["load_s"] = round(time.time() - t0, 1)
            prompts = tasks.prompts(o.prompts, CHAT)
            req("/completion", {"prompt": "warmup", "n_predict": 32, "cache_prompt": False})
            per, dn, da, h = [], 0, 0, hashlib.md5()
            from concurrent.futures import ThreadPoolExecutor
            gen, wall, pn, lat, all_res = 0, 0.0, 0, [], []
            n_jobs = max(len(prompts), 2 * o.users)   # enough requests that all o.users slots stay busy (prompts cycled)
            def one(job):
                r, i = job; t1 = time.time()
                res = req("/completion", {"prompt": prompts[i % len(prompts)], "n_predict": o.n, "temperature": o.temp, "cache_prompt": False, "seed": 1000*r + i})
                res["_lat"] = time.time() - t1; res["_i"] = i % len(prompts); lat.append(res["_lat"]); return res
            if not o.no_decode:
              with ThreadPoolExecutor(o.users) as pool:   # o.users simulated users: each sends its next request when the last one is done
                for r in range(o.reps):
                    t1 = time.time(); results = list(pool.map(one, [(r, i) for i in range(n_jobs)])); wall += time.time() - t1
                    all_res += results
                    for res in results:
                        t = res["timings"]; h.update(res["content"].encode()); gen += t["predicted_n"]; pn += t["prompt_n"]
                        per.append(round(t["predicted_per_second"], 2)); dn += t.get("draft_n", 0); da += t.get("draft_n_accepted", 0)
                rec.update(agg_ts=round(gen / wall, 2) if wall else None, agg_pp_ts=round(pn / wall, 1) if wall else None, requests=len(per),
                           latency_s=round(statistics.mean(lat), 2), latency_max_s=round(max(lat), 2), prompt_tokens=pn, gen_tokens=gen)
                if o.prompts == "mixed":   # short (prose) vs long requests, see tasks.mixed
                    for name, par in (("short", 0), ("long", 1)):
                        g = [x for x in all_res if x["_i"] % 2 == par]
                        rec[name] = dict(tg_ts=round(statistics.mean(x["timings"]["predicted_per_second"] for x in g), 2),
                                         latency_s=round(statistics.mean(x["_lat"] for x in g), 2), latency_max_s=round(max(x["_lat"] for x in g), 2), n=len(g))
                last = per[-n_jobs:]   # the last repetition: the cache has adapted to the bank size and the prompts
                rec.update(tg_ts=round(statistics.mean(per), 2), tg_last=round(statistics.mean(last), 2), tg_sd=round(statistics.stdev(per), 2) if len(per) > 1 else 0, per_prompt=per,
                           accept=round(da/dn, 3) if dn else None, md5=h.hexdigest()[:12])
            if o.pp:
                pps = []
                for r in range(2):
                    t = req("/completion", {"prompt": pp_prompt(), "n_predict": 1, "cache_prompt": False})["timings"]
                    pps.append((t["prompt_n"], round(t["prompt_per_second"], 1)))
                rec["pp"] = pps
    finally:
        os.killpg(s.pid, signal.SIGTERM)
        try: s.wait(60)
        except subprocess.TimeoutExpired: os.killpg(s.pid, signal.SIGKILL)
        peaks.stop = True; time.sleep(0.3)
    rec.update(vram_peak_gib=round(peaks.vram/2**30, 2), gtt_peak_gib=round(peaks.gtt/2**30, 2), mem_avail_min_gib=round(peaks.avail_min/2**30, 2) if peaks.avail_min != float("inf") else None, vram_total_gib=round(hw.vram_total_gib, 2))
    for line in open(ROOT/"bench"/"ab-server.log", errors="replace"):
        if "GPU mode:" in line and "hit rate" in line: rec["cache_stats"] = line.split("GPU mode:", 1)[1].strip()
        if "total (all slots): busy period done" in line:   # --users > 1: the server's own total t/s per busy period (patch 0002)
            rec.setdefault("server_total_ts", []).append(float(line.split(" = ")[-1].split(" t/s")[0]))
    if rec.get("server_total_ts"): rec["server_total_ts"] = rec["server_total_ts"][1:]   # the first busy period is the warmup request
    print(json.dumps(rec), flush=True)
    open(ROOT/"bench"/"ab.jsonl", "a").write(json.dumps(rec) + "\n")
    return 0 if "error" not in rec else 1

if __name__ == "__main__":
    sys.exit(main())
