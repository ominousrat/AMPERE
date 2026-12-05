#!/usr/bin/env python3
"""AMPERE repeatable benchmark via llama-server (supports --moe-cache-mib, which llama-bench lacks).
Sweeps flavour x hipBLASLt x cache MiB. One server per config (crash-isolated), varied prompts so
the expert cache isn't flattered by a single repeated prompt. Results: JSONL, one line per config.
Usage: python3 ampere/bench/run.py --flavours hip,vulkan --cache-mib 0,4096,8192 --out bench/results.jsonl"""
import argparse, json, os, subprocess, sys, time, itertools, pathlib, urllib.request, signal
ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = "/home/rat/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
TOPICS = ["the history of the Roman aqueducts", "how a transistor works", "a Python function that parses CSV",
          "the causes of the French Revolution", "photosynthesis in C4 plants", "a recipe for sourdough bread",
          "Rust ownership and borrowing", "how vaccines train the immune system"]
PORT = 18080

def vram_used():
    try: return round(int(open("/sys/class/drm/card1/device/mem_info_vram_used").read())/2**30, 2)
    except OSError: return None

def post(path, body, timeout):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))

def run_one(cmd, env, o, rec):
    log = open(ROOT/"bench"/"server.log", "w")
    srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None: rec["error"] = "server exited rc=%s" % srv.returncode; return
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                if time.time()-t0 > o.timeout: rec["error"] = "load timeout"; return
                time.sleep(2)
        rec["load_s"] = round(time.time()-t0, 1); rec["vram_gib_loaded"] = vram_used()
        runs = []
        for i in range(o.reps + 1):   # first = warmup, discarded
            filler = ("Background notes: " + "lorem ipsum dolor sit amet " * max(1, o.pp // 6)) if o.pp > 200 else ""
            prompt = f"{filler}\nWrite a detailed explanation of {TOPICS[i % len(TOPICS)]}."
            r = post("/completion", {"prompt": prompt, "n_predict": o.tg, "temperature": 0.7, "cache_prompt": False,
                                     "seed": i}, o.timeout)
            t = r["timings"]
            if i: runs.append({"pp_n": t["prompt_n"], "pp_ts": round(t["prompt_per_second"], 1), "tg_n": t["predicted_n"],
                               "tg_ts": round(t["predicted_per_second"], 1)})
        rec["runs"] = runs; rec["vram_gib_after"] = vram_used()
        rec["tg_ts_mean"] = round(sum(x["tg_ts"] for x in runs)/len(runs), 1)
        rec["pp_ts_mean"] = round(sum(x["pp_ts"] for x in runs)/len(runs), 1)
    finally:
        os.killpg(srv.pid, signal.SIGTERM)
        try: srv.wait(30)
        except subprocess.TimeoutExpired: os.killpg(srv.pid, signal.SIGKILL)
        log.close(); time.sleep(3)
        try: rec["cache_stats"] = [l.split("llama_moe_cache: ",1)[1].strip() for l in open(ROOT/"bench"/"server.log") if "llama_moe_cache: ubatch" in l]
        except OSError: pass

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--flavours", default="hip"); a.add_argument("--cache-mib", default="0,4096,8192")
    a.add_argument("--hipblaslt", default="0,1"); a.add_argument("--pp", type=int, default=512); a.add_argument("--tg", type=int, default=64)
    a.add_argument("--reps", type=int, default=3); a.add_argument("--timeout", type=int, default=900)
    a.add_argument("--model", default=MODEL); a.add_argument("--out", default=str(ROOT/"bench/results.jsonl"))
    a.add_argument("--threads", type=int, default=6); a.add_argument("--ctx", type=int, default=8192)
    a.add_argument("--ngram", default="on", help="lazy-mode for the n-gram table: on(SSD)|off(RAM)")
    a.add_argument("--dry-run", action="store_true")
    o = a.parse_args()
    (ROOT/"bench").mkdir(exist_ok=True)
    lts = o.hipblaslt.split(",")
    for fl, lt, mib in itertools.product(o.flavours.split(","), lts, o.cache_mib.split(",")):
        if fl != "hip" and lt != lts[0]: continue          # hipBLASLt axis only matters for hip
        if fl == "cpu" and int(mib) != 0: continue          # expert cache is GPU-only
        exe = ROOT/f"build/{fl}/bin/llama-server"
        if not exe.exists(): print(f"skip {fl}: not built", file=sys.stderr); continue
        env = dict(os.environ, HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0", ROCBLAS_USE_HIPBLASLT=lt)
        env.pop("HSA_OVERRIDE_GFX_VERSION", None)
        cmd = [str(exe), "-m", o.model, "--port", str(PORT), "-t", str(o.threads), "-c", str(max(o.ctx, o.pp + o.tg + 512)), "-fa", "on",
               "-ctk", "q8_0", "-ctv", "q8_0", "--lazy-mode", o.ngram, "--load-mode", "mmap", "--reasoning", "off", "--no-webui"]
        if fl == "cpu": cmd += ["-ngl", "0"]
        else:
            cmd += ["-ngl", "99", "-cmoe", "-dev", {"hip": "ROCm0", "vulkan": "Vulkan0"}[fl]]
            if int(mib): cmd += ["--moe-cache-mib", mib]
        print(">>", fl, "lt=" + lt, "cache=" + mib, flush=True)
        if o.dry_run: print(" ", " ".join(cmd)); continue
        rec = {"flavour": fl, "hipblaslt": lt if fl == "hip" else None, "cache_mib": int(mib), "ngram_lazy": o.ngram,
               "ctx": o.ctx, "ts": time.strftime("%F %T"), "cmd": " ".join(cmd)}
        t0 = time.time()
        try: run_one(cmd, env, o, rec)
        except Exception as e: rec["error"] = repr(e)
        rec["wall_s"] = round(time.time()-t0, 1)
        open(o.out, "a").write(json.dumps(rec) + "\n")
        print("  ", {k: rec.get(k) for k in ("pp_ts_mean", "tg_ts_mean", "vram_gib_loaded", "error")}, flush=True)
main()
