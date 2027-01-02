"""DFlash2 block-draft support: fetch + convert the draft model for a profile, and find it for `ampere run --dflash2`.

    python3 -m ampere.dflash2 setup [--profile qwen4_35b_a3b] [--outtype q8_0|bf16]   (./ampere.sh dflash2)

The draft (e.g. RadixArk/Qwen4-35B-A3B-Dflash2, 395M params) is converted with the pinned llama.cpp converter, so the GGUF
always matches the engine; community GGUFs made with other converters were reported broken. The converter needs torch: it
runs in its own venv (~/.cache/ampere/convert-venv, CPU torch), nothing is installed system-wide.
"""
import argparse, glob, json, os, subprocess, sys, urllib.request

from ampere.profiles.registry import load_profiles, read_gguf_kv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.environ.get("AMPERE_QUANT_DIR") or os.path.expanduser("~/models-ampere")
VENV = os.path.join(os.environ.get("AMPERE_CACHE") or os.path.expanduser("~/.cache/ampere"), "convert-venv")
SEARCH = [OUT_DIR, os.path.expanduser("~/models")]


def draft_name(cfg, outtype):
    return f"{cfg['name']}-{outtype.upper()}.gguf"


def find_draft(profile, model_path=None):
    """The converted draft for this profile: Q8_0 preferred (same output and speed as BF16, 0.37 GiB less VRAM)."""
    cfg = profile.get("dflash2", {})
    if not cfg.get("supported"):
        return None
    dirs = ([os.path.dirname(os.path.abspath(model_path))] if model_path else []) + SEARCH
    for outtype in ("q8_0", "bf16"):
        for d in dirs:
            p = os.path.join(d, draft_name(cfg, outtype))
            if os.path.exists(p):
                return p
    for d in dirs:
        hits = sorted(glob.glob(os.path.join(d, f"{cfg['name']}*.gguf")))
        if hits:
            return hits[0]
    return None


def check_draft(profile, path):
    """Problems with a draft file for this profile (empty list = OK)."""
    cfg = profile.get("dflash2", {}); kv = read_gguf_kv(path); bad = []
    if kv.get("general.architecture") != "dflash":
        bad.append(f"{os.path.basename(path)} is not a DFlash draft (architecture {kv.get('general.architecture')!r})")
        return bad
    if "dflash.selector_rank" not in kv:
        bad.append("draft has no DFlash2 candidate selector (a DFlash v1 draft?)")
    want = cfg.get("target_layers")
    if want and list(kv.get("dflash.target_layers", [])) != want:
        bad.append(f"draft taps target layers {kv.get('dflash.target_layers')}, profile expects {want}")
    return bad


def _get(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"  {url}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, dst)


def _venv():
    py = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
    try:
        subprocess.run([py, "-c", "import torch, gguf, transformers"], check=True, capture_output=True)
        return py
    except (OSError, subprocess.CalledProcessError):
        pass
    print(f"creating converter venv {VENV} (CPU torch, ~1 GB)")
    subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    pip = [py, "-m", "pip", "install", "-q"]
    idx_flag = "--extra-index-url" if os.name == "nt" else "--index-url"
    subprocess.run(pip + [idx_flag, "https://download.pytorch.org/whl/cpu", "torch"], check=True)
    subprocess.run(pip + ["numpy", "safetensors", "sentencepiece", "transformers", "protobuf", "jinja2"], check=True)
    subprocess.run(pip + ["-e", os.path.join(ROOT, "third_party", "llama.cpp", "gguf-py")], check=True)
    return py


def setup(profile_id, outtype):
    prof = load_profiles()[profile_id]; cfg = prof.get("dflash2", {})
    if not cfg.get("supported"):
        sys.exit(f"profile {profile_id} has no DFlash2 draft")
    if not cfg.get("repo"):
        found = find_draft(prof)
        sys.exit(f"profile {profile_id} has no download recipe: put its draft ({cfg['name']}*.gguf) next to the model"
                 + (f" (found: {found})" if found else ""))
    out = os.path.join(OUT_DIR, draft_name(cfg, outtype))
    if os.path.exists(out):
        print(f"already there: {out}"); return out
    conv = os.path.join(ROOT, "third_party", "llama.cpp", "convert_hf_to_gguf.py")
    if not os.path.exists(conv):
        sys.exit("llama.cpp is not fetched yet: run ./ampere.sh build first")
    src = os.path.join(OUT_DIR, "src"); d_dir = os.path.join(src, cfg["name"]); t_dir = os.path.join(src, cfg["name"] + "-target")
    print(f"downloading the draft {cfg['repo']}@{cfg['revision'][:10]} and the target's tokenizer/config ({cfg['target_repo']})")
    for f in ("config.json", "model.safetensors", "README.md"):
        _get(f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['revision']}/{f}", os.path.join(d_dir, f))
    for f in cfg["target_files"]:
        _get(f"https://huggingface.co/{cfg['target_repo']}/resolve/main/{f}", os.path.join(t_dir, f))
    with open(os.path.join(d_dir, "config.json")) as f:
        arch = json.load(f).get("architectures", [])
    if "DFlash2DraftModel" not in arch:
        sys.exit(f"unexpected draft architecture {arch}")
    py = _venv()
    print(f"converting to {out}")
    subprocess.run([py, conv, d_dir, "--target-model-dir", t_dir, "--outtype", outtype, "--outfile", out], check=True,
                   stdout=subprocess.DEVNULL)
    bad = check_draft(prof, out)
    if bad:
        sys.exit("converted draft failed the check: " + "; ".join(bad))
    print(f"done: {out}\nrun with: ./ampere.sh run <model.gguf> --dflash2")
    return out


def main(argv=None):
    a = argparse.ArgumentParser(prog="ampere.dflash2")
    a.add_argument("action", choices=["setup", "find"])
    a.add_argument("--profile", default="qwen4_35b_a3b")
    a.add_argument("--outtype", default="q8_0", choices=["q8_0", "bf16"])
    o = a.parse_args(argv)
    if o.action == "setup":
        setup(o.profile, o.outtype)
    else:
        print(find_draft(load_profiles()[o.profile]) or "not found (run ./ampere.sh dflash2)")


if __name__ == "__main__":
    main()
