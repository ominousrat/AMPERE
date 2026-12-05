#!/usr/bin/env python3
"""MTP sweep: depth 0 (off)..N on one backend; reports decode t/s and draft acceptance from server timings."""
import json, os, signal, subprocess, sys, time, urllib.request, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]; PORT = 18083
M = os.environ.get("AMPERE_BENCH_MODEL", "/home/rat/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
PROMPTS = ["Explain how a transistor works.", "Write a Python function that parses CSV with quoted fields, with tests.",
           "Summarize the causes of the French Revolution.", "Describe photosynthesis in C4 plants.",
           "Give a sourdough bread recipe with timings.", "Explain Rust ownership and borrowing with examples."]
# "edit" set: rewrite tasks whose output mostly copies the prompt (where n-gram drafting can help)
def _edit_prompts():
    srcs = [ROOT/"ampere/planner/plan.py", ROOT/"ampere/bench/run.py", ROOT/"tools/gguf_dump.py"]
    asks = ["Rename every local variable `f` to `flags` and change nothing else.", "Add a one-line docstring to every function and change nothing else.",
            "Add type hints to every function signature and change nothing else."]
    out = []
    for i in range(6):
        code = srcs[i % 3].read_text()[:3500]
        out.append(f"```python\n{code}\n```\n\n{asks[i % 3]} Output the complete code.\n\n```python\n")
    return out
if os.environ.get("AMPERE_PROMPTS") == "edit": PROMPTS = _edit_prompts()
def req(body):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
def run(flavour, depth, cache, extra, n=200):
    cmd = [str(ROOT/f"build/{flavour}/bin/llama-server"), "-m", M, "-np", "1", "-t", "6", "-c", "4096", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "--lazy-mode", "on", "-ngl", "99"] + (os.environ["AMPERE_PLACE"].split() if os.environ.get("AMPERE_PLACE") else ["-cmoe", "--moe-cache-mib", str(cache)]) + ["-dev", {"hip": "ROCm0", "vulkan": "Vulkan0"}[flavour],
           "--reasoning", "off", "--port", str(PORT), "--no-webui"] + extra
    if depth: cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(depth)]
    log = open(ROOT/"bench"/"mtp-server.log", "w")
    env = dict(os.environ, HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0")
    s = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.time()
        while True:
            if s.poll() is not None: return {"error": f"exit {s.returncode}"}
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                if time.time()-t0 > 600: return {"error": "load timeout"}
                time.sleep(2)
        out = []
        for i, p in enumerate(["warmup"] + PROMPTS):
            t = req({"prompt": p, "n_predict": n, "temperature": 0.0 if "--temp0" in sys.argv else 0.7, "cache_prompt": False, "seed": i})["timings"]
            if i: out.append(t)
        tg = sum(t["predicted_per_second"] for t in out)/len(out)
        dn = sum(t.get("draft_n", 0) for t in out); da = sum(t.get("draft_n_accepted", 0) for t in out)
        return {"tg_ts": round(tg, 1), "per_prompt": [round(t["predicted_per_second"], 1) for t in out], "draft_n": dn, "draft_acc": da,
                "accept": round(da/dn, 3) if dn else None}
    finally:
        os.killpg(s.pid, signal.SIGTERM)
        try: s.wait(30)
        except subprocess.TimeoutExpired: os.killpg(s.pid, signal.SIGKILL)
        log.close(); time.sleep(3)
if __name__ == "__main__":
    fl = sys.argv[1]; cache = int(sys.argv[2]); depths = [int(x) for x in sys.argv[3].split(",")]
    for d in depths:
        r = run(fl, d, cache, os.environ.get("AMPERE_EXTRA", "").split()); r["extra"] = os.environ.get("AMPERE_EXTRA", ""); r.update(flavour=fl, depth=d, cache=cache, model=os.path.basename(M), prompts=os.environ.get("AMPERE_PROMPTS", "chat"))
        print(json.dumps(r), flush=True); open(ROOT/"bench"/"mtp.jsonl", "a").write(json.dumps(r)+"\n")
