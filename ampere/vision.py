"""Vision files (mmproj): fetch the one for a profile, and find it for `ampere run`.

    python3 -m ampere.vision setup [--profile qwen4_35b_a3b]   (./ampere.sh vision)
"""
import argparse, glob, hashlib, os, sys, urllib.request

from ampere.profiles.registry import load_profiles, read_gguf_kv, resolve
from ampere.splits import model_in_dir

OUT_DIR = os.path.expanduser("~/models-ampere")


def find_mmproj(profile, model_path=None):
    """the vision file for this profile: next to the model, or where setup puts it; None if there is none"""
    cfg = profile.get("vision", {})
    if not cfg.get("supported"):
        return None
    if model_path:
        hits = sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(os.path.abspath(model_path))), "*mmproj*.gguf")))
        if hits:
            return hits[0]
    if not cfg.get("name"):
        return None
    p = os.path.join(OUT_DIR, cfg["name"])
    return p if os.path.exists(p) else None


def choose(profile, model_path, opt):
    """--mmproj: auto = the profile's file if it is there, off = None, else a path. ValueError if it cannot be used."""
    if opt == "off":
        return None
    if opt == "auto":
        return find_mmproj(profile, model_path)
    if not profile.get("vision", {}).get("supported"):
        raise ValueError(f"--mmproj: image input is not set up for {profile['identity']['display']}")
    if not os.path.isfile(opt):
        raise ValueError(f"--mmproj: {opt} does not exist")
    return opt


def setup(profile_id):
    cfg = load_profiles()[profile_id].get("vision", {})
    if not cfg.get("supported") or not cfg.get("repo"):
        sys.exit(f"profile {profile_id} has no downloadable vision file")
    out = os.path.join(OUT_DIR, cfg["name"])
    if os.path.exists(out):
        print(f"already there: {out}"); return out
    os.makedirs(OUT_DIR, exist_ok=True)
    url = f"https://huggingface.co/{cfg['repo']}/resolve/{cfg['revision']}/{cfg['file']}"
    print(f"downloading {url}")
    tmp, h = out + ".part", hashlib.sha256()
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk); h.update(chunk)
    if h.hexdigest() != cfg["sha256"]:
        os.remove(tmp); sys.exit("the download does not match its checksum, deleted")
    os.replace(tmp, out)
    print(f"done: {out}")
    return out


def main(argv=None):
    a = argparse.ArgumentParser(prog="ampere.vision")
    a.add_argument("action", choices=["setup", "find"])
    a.add_argument("--profile", default=None)
    a.add_argument("--model", default=None)
    o = a.parse_args(argv)
    if o.action == "setup":
        setup(o.profile or "qwen4_35b_a3b")
    else:
        model = model_in_dir(o.model) if o.model and os.path.isdir(o.model) else o.model
        prof = load_profiles()[o.profile] if o.profile else (resolve(read_gguf_kv(model)) if model else load_profiles()["qwen4_35b_a3b"])
        print(find_mmproj(prof, model) or "")


if __name__ == "__main__":
    main()
