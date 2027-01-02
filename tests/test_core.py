import unittest
from ampere.profiles.registry import load_profiles, resolve, check, score
from ampere.planner.plan import make_plan, UserConfig
from ampere.hw.detect import Hardware

HW = Hardware("t", 16.0, 1.0, 31.9, 20.0, 8, False, 8192, "", [])
QWEN = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 256, "qwen4exp.expert_used_count": 8, "qwen4exp.block_count": 41,
        "qwen4exp.nextn_predict_layers": 1, "qwen4exp.attention.recurrent_layers": [True]*3 + [False] * 38,
        "qwen4exp.ple.ngram_size": 3, "qwen4exp.ple.heads_per_ngram": 8}

class T(unittest.TestCase):
    def test_match_and_fallback(self):
        self.assertEqual(resolve(QWEN)["identity"]["id"], "qwen4_35b_a3b")
        self.assertEqual(resolve({"general.architecture": "llama"})["identity"]["tier"], "generic")
        self.assertEqual(resolve({**QWEN, "qwen4exp.expert_count": 128})["identity"]["id"], "generic")
    def test_check_detects_layer_mismatch(self):
        p = load_profiles()["qwen4_35b_a3b"]
        self.assertTrue(any("total_blocks" in b for b in check(p, {**QWEN, "qwen4exp.block_count": 40})))
    def test_reserve_shrinks_cache(self):
        p = load_profiles()["qwen4_35b_a3b"]
        a = make_plan(p, HW, UserConfig(vram_reserve_gib=2.5), "m").cache_mib; b = make_plan(p, HW, UserConfig(vram_reserve_gib=4.5), "m").cache_mib
        self.assertEqual(a - b, 2048)
    def test_no_medium_and_looping_absent(self):
        p = load_profiles()["qwen4_35b_a3b"]
        with self.assertRaises(ValueError): make_plan(p, HW, UserConfig(reasoning_effort="medium"), "m")
        self.assertFalse(p["looping"]["supported"])
    def test_mtp_enabled_depth2(self):
        p = load_profiles()["qwen4_35b_a3b"]; pl = make_plan(p, HW, UserConfig(mtp=True), "m")
        self.assertIn("draft-mtp", pl.flags); self.assertEqual(pl.flags[pl.flags.index("--spec-draft-n-max") + 1], "2")
    def test_ram_mode_warns_when_tight(self):
        p = load_profiles()["qwen4_35b_a3b"]; tight = Hardware("t", 16, 1, 31.9, 12.0, 8, False, None, "", [])
        self.assertTrue(any("n-gram RAM mode" in w for w in make_plan(p, tight, UserConfig(ngram_mode="ram"), "m").warnings))
    def test_gpu_mode_env_and_gtt_guard(self):
        p = load_profiles()["qwen4_35b_a3b"]
        ok = Hardware("t", 16.0, 1.0, 31.9, 20.0, 8, False, 8192, "", [], gtt_total_gib=15.2)
        pl = make_plan(p, ok, UserConfig(ctx=4096), "m")
        self.assertEqual(pl.env.get("LLAMA_MOE_CACHE_GPU"), "1"); self.assertIn("LLAMA_MOE_CACHE_DUMP", pl.env)
        self.assertEqual(pl.env.get("LLAMA_MTP_DRAFT_VOCAB"), "65536")
        self.assertLess(pl.pinned_gib, 15.2 - 2.5)
        small = Hardware("t", 16.0, 1.0, 31.9, 20.0, 8, False, 8192, "", [], gtt_total_gib=8.0)
        pl2 = make_plan(p, small, UserConfig(ctx=4096), "m")
        self.assertNotIn("LLAMA_MOE_CACHE_GPU", pl2.env); self.assertTrue(any("GPU mode disabled" in w for w in pl2.warnings))
        self.assertNotIn("LLAMA_MOE_CACHE_GPU", make_plan(p, ok, UserConfig(ctx=4096, backend="hip"), "m").env)
if __name__ == "__main__": unittest.main()

class TestChat(unittest.TestCase):
    def test_effort_off_disables_thinking(self):
        from ampere.profiles.chat import chat_kwargs
        p = load_profiles()["qwen4_35b_a3b"]
        self.assertEqual(chat_kwargs(p, "off"), {"reasoning_effort": "off", "enable_thinking": False})
        self.assertEqual(chat_kwargs(p, "high", True), {"reasoning_effort": "high", "enable_thinking": True, "preserve_thinking": True})
        self.assertEqual(chat_kwargs(load_profiles()["generic"], "high"), {})
        with self.assertRaises(ValueError): chat_kwargs(p, "medium")


class TestModelFiles(unittest.TestCase):
    def test_state_file_per_model_and_shards(self):
        from ampere.planner.plan import state_file, model_shards
        prof = {"identity": {"id": "qwen4_35b_a3b"}}
        a = state_file("/s", prof, "/m/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        b = state_file("/s", prof, "/m/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
        self.assertEqual(a, "/s/qwen4_35b_a3b-Qwen4-35B-A3B-UD-IQ4_XS-hot.bin")
        self.assertNotEqual(a, b)
        self.assertEqual(model_shards("/nonexistent/x.gguf"), ["/nonexistent/x.gguf"])


IQ4 = "/home/rat/models/Qwen4-35B-A3B-UD-Q4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

class TestPlannerV2(unittest.TestCase):
    def test_kv_uses_measured_layout(self):
        from ampere.planner.plan import kv_gib
        p = load_profiles()["qwen4_35b_a3b"]
        self.assertAlmostEqual(kv_gib(p, 32768, "q8_0") * 1024, 425.0, delta=1.0)   # 340 + 85 MiB logged by llama-server
    def test_desktop_usage_and_ubatch_shrink_the_bank(self):
        p = load_profiles()["qwen4_35b_a3b"]
        idle = Hardware("t", 16.0, 0.5, 31.9, 20.0, 8, False, 8192, "", [], gtt_total_gib=15.2)
        busy = Hardware("t", 16.0, 1.5, 31.9, 20.0, 8, False, 8192, "", [], gtt_total_gib=15.2)
        a = make_plan(p, idle, UserConfig(ubatch=512), "m").cache_mib
        self.assertEqual(a - make_plan(p, busy, UserConfig(ubatch=512), "m").cache_mib, 1024)
        self.assertLess(make_plan(p, idle, UserConfig(ubatch=2048), "m").cache_mib, a)
        pl = make_plan(p, idle, UserConfig(), "m")
        self.assertEqual(pl.flags[pl.flags.index("-ub") + 1], "1024")
        self.assertEqual(pl.env.get("LLAMA_MOE_CACHE_SPARE"), "16")
    @unittest.skipUnless(__import__("os").path.exists(IQ4), "IQ4_XS model not present")
    def test_dense_from_gguf(self):
        from ampere.planner.plan import gguf_sizes, dense_vram_gib
        g = gguf_sizes(IQ4)
        self.assertAlmostEqual(dense_vram_gib({}, g) * 1024, 2054, delta=8)      # 'Vulkan0 model buffer size = 2053.92 MiB'
        self.assertAlmostEqual(g["trunk_experts"] / 2**30, 16.25, delta=0.01)

class TestQuantize(unittest.TestCase):
    def test_groups(self):
        from ampere.quantize import group_of
        self.assertEqual(group_of("blk.3.attn_qkv_gate.weight", 40), "dense")
        self.assertEqual(group_of("blk.3.ffn_up_exps.weight", 40), "experts")
        self.assertEqual(group_of("blk.40.ffn_up_exps.weight", 40), "mtp")
        self.assertEqual(group_of("output.weight", 40), "output")
        for keep in ("per_layer_token_embd.weight", "token_embd.weight", "blk.0.attn_norm.weight", "blk.0.ffn_gate_inp.weight", "blk.3.indexer.q_proj.weight"):
            self.assertIsNone(group_of(keep, 40), keep)
    @unittest.skipUnless(__import__("os").path.exists(IQ4), "IQ4_XS model not present")
    def test_plan_only_downgrades(self):
        from ampere.quantize import plan
        from ampere.planner.plan import model_shards
        rows, before, after = plan(model_shards(IQ4), "q4_k", ["dense", "output", "experts"])
        self.assertLess(after, before)
        for name, cur, new, _, g in rows:
            if new != cur: self.assertIn(cur, ("q8_0", "q6_K", "q5_K", "bf16", "f16", "f32"), name)
            if cur in ("iq4_xs", "q4_K", "iq4_nl"): self.assertEqual(new, cur, name)   # never re-quantized sideways
            if "per_layer_token_embd" in name: self.assertEqual(new, cur)

class DFlash2(unittest.TestCase):
    def test_replaces_mtp_and_takes_its_vram(self):
        import os, tempfile
        p = load_profiles()["qwen4_35b_a3b"]
        with tempfile.NamedTemporaryFile(suffix=".gguf") as d:
            d.truncate(430 * 2**20)   # Q8_0 draft size
            mtp = make_plan(p, HW, UserConfig(), "m"); d2 = make_plan(p, HW, UserConfig(dflash2=d.name), "m")
            self.assertNotIn("draft-mtp", d2.flags); self.assertIn("draft-dflash2", d2.flags)
            self.assertEqual(d2.flags[d2.flags.index("-md") + 1], d.name)
            self.assertEqual(d2.flags[d2.flags.index("--spec-draft-n-max") + 1], "4")
            self.assertEqual(d2.flags[d2.flags.index("--spec-draft-n-ubatch") + 1], "128")
            self.assertEqual(d2.flags[d2.flags.index("-devd") + 1], "Vulkan0")
            self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB", d2.env)
            # draft 0.42 + 0.24 GiB vs MTP 0.33 + 0.08 GiB: the bank shrinks by ~0.25 GiB
            self.assertTrue(0 < mtp.cache_mib - d2.cache_mib <= 512)
            with self.assertRaises(ValueError): make_plan(p, HW, UserConfig(dflash2=d.name, dflash2_n_max=8), "m")
    def test_generic_profile_refuses(self):
        p = load_profiles()["generic"]
        with self.assertRaises(ValueError): make_plan(p, HW, UserConfig(dflash2=__file__), "m")


def _hw_apu(carve=0.5, gtt=62.0, ram=123.0, avail=115.0, gtt_used=0.3):
    """Strix Halo, 128 GB, 512 MB BIOS carve-out (MemTotal excludes it), default GTT = half of RAM."""
    return Hardware("apu", carve, 0.2, ram, avail, 32, True, 8192, "/sys/class/drm/card0", [], gtt_total_gib=gtt, gtt_used_gib=gtt_used, gfx="gfx1151")

class TestUnified(unittest.TestCase):
    def test_all_weights_on_igpu(self):
        from ampere.planner.plan import default_ctx, default_ubatch, default_vram_reserve
        p = load_profiles()["qwen4_35b_a3b"]; hw = _hw_apu()
        self.assertEqual((default_ctx(hw), default_ubatch(p, hw), default_vram_reserve(hw)), (32768, 1024, 2.5))  # not the small-card values
        pl = make_plan(p, hw, UserConfig(), "m")
        self.assertIn("-ngl", pl.flags); self.assertNotIn("-cmoe", pl.flags); self.assertNotIn("--moe-cache-mib", pl.flags)
        self.assertFalse(any(k.startswith("LLAMA_MOE_CACHE") for k in pl.env)); self.assertEqual(pl.pinned_gib, 0.0)
        self.assertIn("draft-mtp", pl.flags); self.assertEqual(pl.env.get("LLAMA_MTP_DRAFT_VOCAB"), "65536")
        self.assertEqual(pl.warnings, [])
        u = pl.unified   # profile fallback: dense 2.42 + experts 18.77 x 41/40 + KV + overhead + ubatch + MTP
        self.assertAlmostEqual(u["need"], 2.42 + 18.77 * 41 / 40 + 0.415 + 0.30 + 0.26 + 0.41, delta=0.05)
        self.assertAlmostEqual(u["from_carve"] + u["from_sys"], u["need"], delta=0.01)
        self.assertNotIn("draft-mtp", make_plan(p, hw, UserConfig(mtp=False), "m").flags)
    def test_ram_is_counted_once(self):
        p = load_profiles()["qwen4_35b_a3b"]
        # 96 GiB carve-out: everything comes from it, nothing from system RAM
        big = make_plan(p, _hw_apu(carve=96.0, gtt=14.0, ram=27.0, avail=20.0), UserConfig(), "m")
        self.assertEqual(big.unified["from_sys"], 0.0); self.assertEqual(big.warnings, [])
        # GTT is a cap on RAM, not extra memory: plenty of GTT but too little MemAvailable must warn
        tight = make_plan(p, _hw_apu(gtt=62.0, ram=31.0, avail=24.0), UserConfig(), "m")
        self.assertTrue(any("of RAM" in w for w in tight.warnings)); self.assertGreaterEqual(tight.unified["gtt_left"], 0)
        small_gtt = make_plan(p, _hw_apu(gtt=15.5, ram=60.0, avail=55.0), UserConfig(), "m")
        self.assertTrue(any("GTT" in w for w in small_gtt.warnings))
    def test_opt_out_and_dgpu_unchanged(self):
        p = load_profiles()["qwen4_35b_a3b"]
        self.assertIn("-cmoe", make_plan(p, _hw_apu(carve=16.0), UserConfig(unified=False), "m").flags)
        self.assertIsNone(make_plan(p, HW, UserConfig(), "m").unified)
        self.assertIn("-cmoe", make_plan(p, HW, UserConfig(), "m").flags)
        self.assertNotIn("-cmoe", make_plan(p, _hw_apu(), UserConfig(backend="cpu"), "m").flags)

class TestDetectAPU(unittest.TestCase):
    def _card(self, root, n, dev, vram, gc=None, gtt=0):
        import os
        d = os.path.join(root, "class/drm", f"card{n}", "device"); os.makedirs(d)
        for k, v in dict(vendor="0x1002", device=dev, mem_info_vram_total=vram, mem_info_vram_used=0, mem_info_gtt_total=gtt, mem_info_gtt_used=0).items():
            open(os.path.join(d, k), "w").write(str(v))
        if gc:
            g = os.path.join(d, "ip_discovery/die/0/GC/0"); os.makedirs(g)
            for k, v in zip(("major", "minor", "revision"), gc): open(os.path.join(g, k), "w").write(str(v))
    def test_classify_and_prefer_dgpu(self):
        import os, tempfile
        from ampere.hw.detect import detect
        os.environ.pop("AMPERE_UNIFIED", None)
        with tempfile.TemporaryDirectory() as r:   # the dev machine: RX 9060 XT + Raphael iGPU
            self._card(r, 0, "0x7590", 16 << 30, (12, 0, 1)); self._card(r, 1, "0x164e", 512 << 20, (10, 3, 6))
            h = detect(sysfs=r); self.assertFalse(h.unified); self.assertTrue(h.drm_card.endswith("card0"))
        with tempfile.TemporaryDirectory() as r:   # a dGPU with less VRAM than a big APU carve-out still wins
            self._card(r, 0, "0x1586", 64 << 30, (11, 5, 1), gtt=32 << 30); self._card(r, 1, "0x7590", 16 << 30, (12, 0, 1))
            self.assertTrue(detect(sysfs=r).drm_card.endswith("card1"))
        with tempfile.TemporaryDirectory() as r:   # Strix Halo alone; PCI-ID fallback without ip_discovery
            self._card(r, 0, "0x1586", 512 << 20, None, gtt=62 << 30)
            h = detect(sysfs=r)
            self.assertTrue(h.unified); self.assertEqual(h.gfx, "gfx1151"); self.assertIn("Strix Halo", h.gpu_name); self.assertAlmostEqual(h.gtt_total_gib, 62)
            os.environ["AMPERE_UNIFIED"] = "0"
            try: self.assertFalse(detect(sysfs=r).unified)
            finally: os.environ.pop("AMPERE_UNIFIED")

    def test_default_backend_by_gpu(self):
        """The native engine is HIP code for RDNA4: without --backend, only an AMD dGPU gets it."""
        from ampere.planner.plan import default_run_backend
        nvidia = Hardware("t", 6.0, 0.9, 15.3, 8.0, 8, False, 8192, "", [], vendor="nvidia")
        self.assertEqual([default_run_backend(h) for h in (HW, nvidia, _hw_apu())], ["native", "cuda", "vulkan"])


class TestPlacement(unittest.TestCase):
    """--ngram / --experts vram|ram|ssd and --force-* (planner side; the engine side is patch 0002, LLAMA_AMPERE_*)."""
    P = load_profiles()["qwen4_35b_a3b"]
    APU = Hardware("t", 0.5, 0.46, 124.9, 118.0, 32, True, 8192, "", [], gtt_total_gib=117.2, gtt_used_gib=0.7, gfx="gfx1151")
    DGPU = Hardware("t", 16.0, 1.0, 31.9, 20.0, 8, False, 8192, "", [], gtt_total_gib=15.2)

    def plan(self, hw, **kw):
        return make_plan(self.P, hw, UserConfig(ctx=8192, **kw), "m")

    def test_defaults_unchanged(self):
        a = self.plan(self.APU); d = self.plan(self.DGPU)
        self.assertEqual(a.placement, dict(ngram="ssd", experts="vram", ngram_force=False, experts_force=False))
        self.assertNotIn("-cmoe", a.flags); self.assertIn("-cmoe", d.flags); self.assertEqual(d.placement["experts"], "ram")
        for p in (a, d):
            self.assertEqual(p.flags[p.flags.index("--lazy-mode") + 1], "on")
            self.assertFalse(any(k.startswith("LLAMA_AMPERE_") for k in p.env))

    def test_ngram_vram_apu(self):
        base = self.plan(self.APU); p = self.plan(self.APU, ngram_mode="vram")
        self.assertIn("-ot", p.flags); self.assertTrue(p.flags[p.flags.index("-ot") + 1].endswith("=Vulkan0"))
        self.assertEqual(p.flags[p.flags.index("--lazy-mode") + 1], "off")
        self.assertEqual(p.env["LLAMA_AMPERE_NGRAM_CHUNK_MIB"], "4000")
        self.assertAlmostEqual(p.unified["need"] - base.unified["need"], 10.8, delta=0.05)

    def test_ngram_vram_cuda_not_chunked(self):
        p = self.plan(self.DGPU, ngram_mode="vram", backend="cuda", ngram_force=True)
        self.assertIn("CUDA0", p.flags[p.flags.index("-ot") + 1]); self.assertNotIn("LLAMA_AMPERE_NGRAM_CHUNK_MIB", p.env)

    def test_vram_that_does_not_fit_needs_force(self):
        with self.assertRaises(ValueError): self.plan(self.DGPU, experts_mode="vram")
        p = self.plan(self.DGPU, experts_mode="vram", experts_force=True)
        self.assertNotIn("-cmoe", p.flags); self.assertNotIn("--moe-cache-mib", p.flags)
        self.assertTrue(any("forced" in w for w in p.warnings))
        self.assertIn("exps", p.env["LLAMA_AMPERE_PLACE_EVICT"])   # forced vram: the page-cache copy is dropped

    def test_experts_ram_and_ssd_on_apu(self):
        r = self.plan(self.APU, experts_mode="ram"); s = self.plan(self.APU, experts_mode="ssd", experts_force=True)
        for p in (r, s): self.assertIn("-cmoe", p.flags); self.assertNotIn("--moe-cache-mib", p.flags)
        self.assertGreater(r.unified["host"], s.unified["host"] + 10)     # ram counts the experts as resident host memory
        self.assertLess(r.unified["need"], self.plan(self.APU).unified["need"] - 10)
        self.assertNotIn("LLAMA_AMPERE_PLACE_LOCK", r.env)
        self.assertIn("exps", s.env["LLAMA_AMPERE_PLACE_EVICT"])

    def test_experts_ssd_dgpu_drops_gpu_mode(self):
        p = self.plan(self.DGPU, experts_mode="ssd")
        self.assertIn("--moe-cache-mib", p.flags); self.assertNotIn("LLAMA_MOE_CACHE_GPU", p.env)
        self.assertEqual(self.plan(self.DGPU).env.get("LLAMA_MOE_CACHE_GPU"), "1")

    def test_force_ram_locks_and_force_ssd_evicts(self):
        r = self.plan(self.APU, ngram_mode="ram", ngram_force=True)
        self.assertIn("per_layer_token_embd", r.env["LLAMA_AMPERE_PLACE_LOCK"])
        self.assertTrue(any("memlock" in w for w in r.warnings))           # 8 MiB limit: faulted in, not pinned
        s = self.plan(self.APU, ngram_force=True)
        self.assertIn("per_layer_token_embd", s.env["LLAMA_AMPERE_PLACE_EVICT"]); self.assertNotIn("LLAMA_AMPERE_PLACE_LOCK", s.env)
        both = self.plan(self.APU, ngram_mode="ram", ngram_force=True, experts_mode="ram", experts_force=True)
        import re
        rx = re.compile(both.env["LLAMA_AMPERE_PLACE_LOCK"])
        for name, hit in (("per_layer_token_embd.weight", True), ("per_layer_token_embd.weight_c2", True), ("blk.7.ffn_gate_exps.weight", True),
                          ("blk.7.ffn_down_exps.weight", True), ("blk.7.ffn_gate_shexp.weight", False), ("token_embd.weight", False)):
            self.assertEqual(bool(rx.search(name)), hit, name)

    def test_cpu_backend_rejects_vram(self):
        with self.assertRaises(ValueError): self.plan(self.APU, backend="cpu", ngram_mode="vram")
        with self.assertRaises(ValueError): self.plan(self.APU, ngram_mode="disk")

class TestPrune(unittest.TestCase):
    """tools/prune_experts.py output: the profile still matches, and the hot-expert seed is renumbered to the kept experts."""
    def _gguf(self, path, kv):
        import struct, sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
        from prune_experts import kv_bytes
        body = b"".join(kv_bytes(k, t, v) for k, t, v in kv)
        with open(path, "wb") as f: f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + body)
    def test_pruned_file_matches_and_seed_is_renumbered(self):
        import os, struct, tempfile
        from ampere.profiles.registry import read_gguf_kv
        from ampere.planner.plan import pruned_seed
        p = load_profiles()["qwen4_35b_a3b"]
        self.assertEqual(resolve({**QWEN, "qwen4exp.expert_count": 192, "ampere.prune.expert_count_orig": 256})["identity"]["id"], "qwen4_35b_a3b")
        self.assertFalse(any("experts:" in b for b in check(p, {**QWEN, "qwen4exp.expert_count": 192, "ampere.prune.expert_count_orig": 256})))
        with tempfile.TemporaryDirectory() as d:
            kept = [0, 3, 5, 7, 1, 2, 4, 6]   # 2 layers x 4 of 8 experts
            m = os.path.join(d, "m.gguf")
            self._gguf(m, [("general.architecture", 8, "qwen4exp"), ("qwen4exp.expert_count", 4, 4),
                           ("ampere.prune.expert_count_orig", 4, 8), ("ampere.prune.kept", 9, kept)])
            self.assertEqual(read_gguf_kv(m, full_arrays=("ampere.prune.kept",))["ampere.prune.kept"], kept)
            seed = os.path.join(d, "seed.bin")
            old = list(range(10, 18)) + [-1, 21, -1, 23, 24, -1, 26, -1]
            with open(seed, "wb") as f: f.write(struct.pack("<3i16i", 0x4d4f4543, 2, 8, *old))
            out = pruned_seed(seed, m, d, p)
            raw = open(out, "rb").read()
            self.assertEqual(struct.unpack("<3i", raw[:12]), (0x4d4f4543, 2, 4))
            self.assertEqual(list(struct.unpack("<8i", raw[12:])), [10, 13, 15, 17, 21, -1, 24, 26])
            self._gguf(m, [("general.architecture", 8, "qwen4exp"), ("qwen4exp.expert_count", 4, 256)])
            self.assertIsNone(pruned_seed(seed, m, d, p))


class TestUsers(unittest.TestCase):
    """--users N: N llama-server slots, each with its own --ctx of KV and its own recurrent state."""
    P = load_profiles()["qwen4_35b_a3b"]
    APU = TestPlacement.APU; DGPU = TestPlacement.DGPU

    def plan(self, hw, **kw):
        return make_plan(self.P, hw, UserConfig(ctx=8192, **kw), "m")

    def arg(self, p, k):
        return p.flags[p.flags.index(k) + 1]

    def test_one_user_is_the_old_plan(self):
        for hw in (self.APU, self.DGPU):
            self.assertEqual(self.plan(hw).flags, self.plan(hw, users=1).flags)
            p = self.plan(hw); self.assertEqual((self.arg(p, "-np"), self.arg(p, "-c")), ("1", "8192"))

    def test_slots_and_total_context(self):
        p = self.plan(self.DGPU, users=4)
        self.assertEqual((self.arg(p, "-np"), self.arg(p, "-c")), ("4", str(4 * 8192)))
        self.assertNotIn("-kvu", p.flags)   # separate per-slot KV: each slot keeps exactly --ctx

    def test_memory_grows_with_users(self):
        one, four = self.plan(self.DGPU), self.plan(self.DGPU, users=4)
        self.assertLess(four.cache_mib, one.cache_mib)   # the extra KV + recurrent state comes out of the expert bank
        a, b = self.plan(self.APU).unified["need"], self.plan(self.APU, users=4).unified["need"]
        self.assertGreater(b - a, 3 * 68 / 1024)        # at least 3 more recurrent states, plus KV

    def test_invalid_and_cuda_mtp_warning(self):
        with self.assertRaises(ValueError): self.plan(self.DGPU, users=0)
        self.assertTrue(any("#30368" in w for w in self.plan(self.DGPU, users=2, backend="cuda").warnings))
        self.assertFalse(any("#30368" in w for w in self.plan(self.DGPU, users=2).warnings))


MUSE_KV = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": 52}

class TestDense(unittest.TestCase):
    """Muse-Glimmer-1.5-30B: a dense model larger than the VRAM budget (profile fallback sizes, file not read)."""
    P = load_profiles()["muse_glimmer_30b"]

    def test_matches_muse(self):
        self.assertEqual(resolve(MUSE_KV)["identity"]["id"], "muse_glimmer_30b")
        self.assertEqual(resolve({**MUSE_KV, "muse-glimmer.block_count": 40})["identity"]["id"], "generic")

    def test_ffn_split_keeps_head_on_gpu(self):
        p = make_plan(self.P, HW, UserConfig(), "m")
        self.assertNotIn("-cmoe", p.flags); self.assertNotIn("--moe-cache-mib", p.flags)
        self.assertEqual(p.flags[p.flags.index("-ngl") + 1], "99")
        ot = p.flags[p.flags.index("-ot") + 1]
        self.assertTrue(ot.endswith(r")\.ffn_(up|gate|down)\.weight=CPU"))
        self.assertEqual(p.dense["gpu_layers"] + len(p.dense["cpu_layers"]), 52)
        self.assertEqual(p.dense["cpu_layers"], list(range(len(p.dense["cpu_layers"]))))   # the first layers go to RAM
        self.assertTrue(0 < len(p.dense["cpu_layers"]) < 52)
        # a larger reserve or a draft moves more layers to the CPU; a big card needs no -ot
        more = make_plan(self.P, HW, UserConfig(vram_reserve_gib=4.0), "m")
        self.assertGreater(len(more.dense["cpu_layers"]), len(p.dense["cpu_layers"]))
        big = Hardware("t", 32.0, 1.0, 31.9, 20.0, 8, False, 8192, "", [])
        self.assertNotIn("-ot", make_plan(self.P, big, UserConfig(), "m").flags)

    def test_dflash2_block_16(self):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".gguf") as d:
            d.truncate(1784 * 2**20)
            nod = make_plan(self.P, HW, UserConfig(), "m"); d2 = make_plan(self.P, HW, UserConfig(dflash2=d.name), "m")
            self.assertEqual(d2.flags[d2.flags.index("--spec-draft-n-max") + 1], "4")
            self.assertGreater(len(d2.dense["cpu_layers"]), len(nod.dense["cpu_layers"]))   # the draft's VRAM comes out of the FFN layers
            make_plan(self.P, HW, UserConfig(dflash2=d.name, dflash2_n_max=15), "m")
            with self.assertRaises(ValueError): make_plan(self.P, HW, UserConfig(dflash2=d.name, dflash2_n_max=16), "m")
            with self.assertRaises(ValueError):   # Qwen's draft keeps block 8
                make_plan(load_profiles()["qwen4_35b_a3b"], HW, UserConfig(dflash2=d.name, dflash2_n_max=8), "m")

    @unittest.skipUnless(__import__("os").path.isdir("/home/rat/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL"), "Muse model not present")
    def test_real_file_and_draft(self):
        from ampere.splits import model_in_dir
        from ampere.dflash2 import find_draft, check_draft
        from ampere.planner.plan import gguf_sizes
        d = "/home/rat/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL"
        m = model_in_dir(d); self.assertTrue(m.endswith("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"))
        g = gguf_sizes(m); self.assertEqual(len(g["dense_ffn"]), 52)
        self.assertAlmostEqual(sum(g["dense_ffn"].values()) / 2**30, 10.86, delta=0.01)
        draft = find_draft(self.P, m); self.assertTrue(draft and "dflash" in draft)
        self.assertEqual(check_draft(self.P, draft), [])


NEMO_KV = {"general.architecture": "nemochonk", "nemochonk.expert_count": 512, "nemochonk.expert_used_count": 10, "nemochonk.block_count": 40}

class TestNemoChonk(unittest.TestCase):
    P = load_profiles()["nemochonk_95b_a7b"]

    def test_matches(self):
        self.assertEqual(resolve(NEMO_KV)["identity"]["id"], "nemochonk_95b_a7b")
        self.assertEqual(check(self.P, NEMO_KV), [])

    def test_experts_stream_from_the_file_on_a_dgpu(self):
        p = make_plan(self.P, HW, UserConfig(mtp=False), "m")
        self.assertEqual(p.placement["experts"], "ssd")
        self.assertIn("-cmoe", p.flags); self.assertIn("--moe-cache-mib", p.flags)
        self.assertNotIn("LLAMA_MOE_CACHE_GPU", p.env)            # never pins the experts
        self.assertEqual(make_plan(self.P, HW, UserConfig(mtp=False, experts_mode="ram"), "m").placement["experts"], "ram")
        self.assertEqual(make_plan(load_profiles()["qwen4_35b_a3b"], HW, UserConfig(), "m").placement["experts"], "ram")   # unchanged

    def test_big_ubatch_reserves_its_compute_buffer(self):
        # measured: -ub 4096 needs 2.85 GiB more than -ub 512 (262k-token logits), the general estimate was 1.6
        mib = lambda ub: make_plan(self.P, HW, UserConfig(mtp=False, ubatch=ub), "m").cache_mib
        self.assertGreaterEqual(mib(512) - mib(4096), 2.85 * 1024 - 256)

    def test_backend_and_options_without_backend(self):
        from types import SimpleNamespace as NS
        from ampere.cli import pick_backend, fit_options
        self.assertEqual(pick_backend(NEMO_KV, HW), "native")
        self.assertEqual(pick_backend({"general.architecture": "llama"}, HW), "vulkan")
        self.assertEqual(pick_backend({"general.architecture": "qwen4exp"}, HW), "native")
        opts = dict(backend="vulkan", dflash2="auto", dflash2_n_max=7, effort="off", wide_verify=32, learn=True, prompt_ckpts=None, requant="auto")
        o = NS(**opts); notes = " ".join(fit_options(o, self.P))
        self.assertEqual((o.dflash2, o.effort), (None, "low"))
        for flag in ("--dflash2", "--effort off", "--wide-verify", "--learn"): self.assertIn(flag, notes)
        o = NS(**{**opts, "backend": "native", "requant": "off"}, kv_type_k="q8_0", kv_type_v="q4_0"); notes = " ".join(fit_options(o, self.P))
        self.assertEqual(o.wide_verify, 16); self.assertIn("--wide-verify 32", notes)
        self.assertEqual((o.dflash2, o.effort, o.kv_type_k, o.kv_type_v, o.requant), (None, "low", None, None, "off"))
        self.assertIn("--kv-type", notes); self.assertNotIn("--requant", notes); self.assertNotIn("--learn", notes)
        q = NS(**{**opts, "backend": "native"})   # Qwen4 on the native engine: nothing changes
        self.assertEqual(fit_options(q, load_profiles()["qwen4_35b_a3b"]), []); self.assertEqual((q.dflash2, q.effort), ("auto", "off"))

    @unittest.skipUnless(__import__("os").path.isdir("/home/rat/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL"), "NemoChonk not present")
    def test_real_file(self):
        from ampere.splits import model_in_dir
        from ampere.planner.plan import gguf_sizes
        from ampere.profiles.registry import read_gguf_kv
        m = model_in_dir("/home/rat/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL"); self.assertIn("-00001-of-00002", m)
        self.assertEqual(resolve(read_gguf_kv(m))["identity"]["id"], "nemochonk_95b_a7b")
        self.assertAlmostEqual(gguf_sizes(m)["all_experts"] / 2**30, 44.62, delta=0.01)   # both shards counted


class TestBorrowedTable(unittest.TestCase):
    """A model without its second shard uses the n-gram table of another quantization of the same model."""
    def _shard(self, path, kv, tensors):
        import os, struct
        def st(s): return struct.pack("<Q", len(s)) + s.encode()
        def val(v):
            if isinstance(v, str): return struct.pack("<I", 8) + st(v)
            if isinstance(v, list): return struct.pack("<IIQ", 9, 4, len(v)) + struct.pack(f"<{len(v)}I", *v)
            return struct.pack("<II", 4, v)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(st(k) + val(v) for k, v in kv.items()))
            f.write(b"".join(st(t) + struct.pack("<IQIQ", 1, 1, 0, 0) for t in tensors))

    def _model(self, root, name, base="Q", sizes=(7, 11), second=("per_layer_token_embd.weight",), total=3):
        import os
        first = os.path.join(root, name, f"{name}-00001-of-00002.gguf")
        self._shard(first, {"general.architecture": "qwen4exp", "general.name": base, "qwen4exp.ple.head_vocab_sizes": list(sizes),
                            "split.count": 2, "split.tensors.count": total}, ["a", "b"])
        if second: self._shard(first.replace("-00001-", "-00002-"), {"split.no": 1, "split.count": 2}, second)
        return first

    def _resolve(self, first, out):
        import contextlib, io
        from ampere.splits import resolve_split
        with contextlib.redirect_stderr(io.StringIO()): return resolve_split(first, out)

    def test_same_model(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            root, out = os.path.join(d, "models"), os.path.join(d, "out")
            donor = self._model(root, "donor"); m = self._model(root, "m", second=None)
            r = self._resolve(m, out)
            self.assertEqual(os.path.realpath(r), os.path.realpath(m))
            self.assertEqual(os.path.realpath(r.replace("-00001-", "-00002-")), os.path.realpath(donor.replace("-00001-", "-00002-")))
            self.assertEqual(self._resolve(donor, out), donor)   # a complete model is left alone

    def test_refused(self):
        import os, tempfile
        for donor, own in (({"base": "other"}, {}), ({"sizes": (7, 13)}, {}), ({"second": ("c",)}, {}), ({"total": 4}, {"total": 4})):
            with tempfile.TemporaryDirectory() as d:
                self._model(os.path.join(d, "models"), "donor", **donor)
                m = self._model(os.path.join(d, "models"), "m", second=None, **own)
                self.assertEqual(self._resolve(m, os.path.join(d, "out")), m)


class TestExpertsPerToken(unittest.TestCase):
    """--experts-per-token N: checked against the model file, then handed to the native engine or to our llama.cpp patch."""
    _gguf = TestPrune._gguf

    def _plan(self, *args):
        import os, subprocess, sys
        r = subprocess.run([sys.executable, "-m", "ampere", "plan", *args], capture_output=True, text=True, cwd=os.path.join(os.path.dirname(__file__), ".."))
        return r.returncode, r.stdout + r.stderr

    def test_the_models_own_number_and_the_range(self):
        from ampere.profiles.registry import experts_per_token, check_experts_per_token
        dense = {"general.architecture": "llama", "llama.block_count": 2}
        self.assertEqual([experts_per_token(kv) for kv in (QWEN, NEMO_KV, dense)], [8, 10, 0])
        self.assertEqual(experts_per_token({**NEMO_KV, "nemochonk.expert_used_count": [0, 10, 6]}), 10)   # per layer
        for n in (1, 8, 12, 16): self.assertEqual(check_experts_per_token(QWEN, n), 8)   # more than its own number is fine too
        four = {**QWEN, "qwen4exp.expert_count": 4, "qwen4exp.expert_used_count": 2}
        for kv, n, text in ((QWEN, 0, "1 to 16"), (QWEN, 17, "1 to 16"), (NEMO_KV, 17, "1 to 16"), (four, 5, "1 to 4"), (dense, 2, "has none")):
            with self.assertRaisesRegex(ValueError, text): check_experts_per_token(kv, n)

    def test_plan_on_the_native_engine(self):
        import os, tempfile
        with tempfile.TemporaryDirectory() as d:
            m = os.path.join(d, "m.gguf")
            self._gguf(m, [("general.architecture", 8, "qwen4exp"), ("qwen4exp.expert_count", 4, 256), ("qwen4exp.expert_used_count", 4, 8), ("qwen4exp.block_count", 4, 41)])
            native = lambda *a: self._plan(m, "--backend", "native", *a)   # by name: the default depends on this PC's GPU
            code, out = native("--experts-per-token", "6"); self.assertEqual(code, 0, out); self.assertIn("experts per token 6 instead of 8 (lossy)", out)
            code, out = native("--experts-per-token", "12"); self.assertEqual(code, 0, out); self.assertIn("experts per token 12 instead of 8", out); self.assertNotIn("lossy", out)
            for args in ((), ("--experts-per-token", "8")):   # the default and the model's own number are the same thing
                code, out = native(*args); self.assertEqual(code, 0, out); self.assertNotIn("instead of", out)
            for n in ("0", "17"):
                code, out = native("--experts-per-token", n); self.assertEqual(code, 1); self.assertIn("choose 1 to 16", out)
            self._gguf(m, [("general.architecture", 8, "qwen4exp"), ("qwen4exp.expert_count", 4, 256), ("qwen4exp.expert_used_count", 9, [8] * 80)])
            from ampere.profiles.registry import experts_per_token, read_gguf_kv
            self.assertEqual(experts_per_token(read_gguf_kv(m)), 8)   # a long per-layer list is not summarised away

    @unittest.skipUnless(__import__("os").path.exists(IQ4), "model not present")
    def test_plan_on_llama_cpp(self):
        code, out = self._plan(IQ4, "--backend", "vulkan", "--experts-per-token", "6")
        self.assertEqual(code, 0, out); self.assertIn("'LLAMA_AMPERE_MOE_EXPERTS': '6'", out); self.assertIn("experts per token: 6 instead of 8 (lossy)", out)
        code, out = self._plan(IQ4, "--backend", "vulkan", "--experts-per-token", "12")
        self.assertEqual(code, 0, out); self.assertIn("--override-kv qwen4exp.expert_used_count=int:12", out); self.assertNotIn("LLAMA_AMPERE_MOE_EXPERTS", out)
        self.assertNotIn("LLAMA_AMPERE_MOE_EXPERTS", self._plan(IQ4, "--backend", "vulkan")[1])


Q35_DIR = "/home/rat/models/Qwen3.5-0.8B-Q4_K_M"
Q35_KV = {"general.architecture": "qwen35", "qwen35.block_count": 24}

class TestDenseWithoutProfile(unittest.TestCase):
    """A dense file must never get the MoE flags: llama.cpp aborts with 'MoE cache requires a MoE model' (Qwen3.5-0.8B, 2026-12-20)."""

    def test_generic_dense_file_gets_no_moe_flags(self):
        from unittest import mock
        sizes = dict(trunk_experts=0, all_experts=0, ngram=0, token_embd=200 * 2**20, total=500 * 2**20, n_trunk=24, n_expert=0,
                     n_block=24, dense_ffn={i: 6 * 2**20 for i in range(24)})
        with mock.patch("ampere.planner.plan.gguf_sizes", return_value=sizes):
            p = make_plan(load_profiles()["generic"], HW, UserConfig(users=4, ctx=65536, ubatch=2048, vram_reserve_gib=0.5), "m")
        self.assertNotIn("-cmoe", p.flags); self.assertNotIn("--moe-cache-mib", p.flags)
        self.assertEqual(p.flags[p.flags.index("-ngl") + 1], "99"); self.assertNotIn("-ot", p.flags)
        self.assertEqual((p.dense["gpu_layers"], p.dense["cpu_layers"]), (24, []))
        # a MoE file under the generic profile keeps the expert cache
        with mock.patch("ampere.planner.plan.gguf_sizes", return_value=dict(sizes, all_experts=2**30, trunk_experts=2**30, n_expert=64)):
            self.assertIn("-cmoe", make_plan(load_profiles()["generic"], HW, UserConfig(), "m").flags)

    def test_qwen35_profile(self):
        p = load_profiles()["qwen35_0_8b"]
        self.assertEqual(resolve(Q35_KV)["identity"]["id"], "qwen35_0_8b")
        self.assertEqual(resolve({**Q35_KV, "qwen35.block_count": 32})["identity"]["id"], "generic")
        self.assertEqual(check(p, Q35_KV), [])
        pl = make_plan(p, HW, UserConfig(users=4, ctx=65536), "m")   # file not read: profile fallbacks
        self.assertNotIn("-cmoe", pl.flags); self.assertEqual(pl.dense["cpu_layers"], [])

    @unittest.skipUnless(__import__("os").path.isdir(Q35_DIR), "Qwen3.5-0.8B not present")
    def test_real_file(self):
        from ampere.splits import model_in_dir
        from ampere.profiles.registry import read_gguf_kv
        m = model_in_dir(Q35_DIR); kv = read_gguf_kv(m); p = resolve(kv)
        self.assertEqual(p["identity"]["id"], "qwen35_0_8b"); self.assertEqual(check(p, kv), [])
        pl = make_plan(p, HW, UserConfig(users=4, ctx=65536, ubatch=2048, vram_reserve_gib=0.5), m)
        self.assertNotIn("-cmoe", pl.flags); self.assertEqual(pl.dense["gpu_layers"], 24)


AGNES_KV = {**QWEN, "qwen4exp.block_count": 49,
            "qwen4exp.attention.recurrent_layers": ([True, True, True, False] * 12) + [False]}
AGNES_DIR = "/home/rat/models/Agnes-3.1-Flash-Q4_K_M"


class TestAgnes31Flash(unittest.TestCase):
    def test_profile_and_options(self):
        from types import SimpleNamespace
        from ampere.cli import fit_options
        from ampere.vision import find_mmproj
        p = resolve(AGNES_KV)
        self.assertEqual(p["identity"]["id"], "agnes_3_1_flash")
        self.assertEqual(check(p, AGNES_KV), [])
        # Qwen4-35B-A3B still matches its own 41-block profile, and unknown block counts fall back to generic
        self.assertEqual(resolve(QWEN)["identity"]["id"], "qwen4_35b_a3b")
        self.assertEqual(resolve({**QWEN, "qwen4exp.block_count": 65})["identity"]["id"], "generic")
        # no DFlash2 draft for Agnes, and reasoning_effort="medium" is accepted
        o = SimpleNamespace(dflash2="auto", dflash2_n_max=7, effort="off", backend="native",
                            wide_verify=None, learn=False, prompt_ckpts=None, requant="auto", kv_type_k=None, kv_type_v=None)
        notes = fit_options(o, p)
        self.assertIsNone(o.dflash2); self.assertEqual(o.dflash2_n_max, 0)
        self.assertTrue(any("--dflash2 ignored" in n for n in notes))
        pl = make_plan(p, HW, UserConfig(reasoning_effort="medium"), "m")
        self.assertIn("-cmoe", pl.flags)
        # must never fall back to Qwen4's mmproj when none is next to the model
        self.assertIsNone(find_mmproj(p, None))

    @unittest.skipUnless(__import__("os").path.isdir(AGNES_DIR), "Agnes-3.1-Flash not present")
    def test_real_file(self):
        from ampere.splits import model_in_dir
        from ampere.profiles.registry import read_gguf_kv
        from ampere.vision import find_mmproj
        m = model_in_dir(AGNES_DIR); kv = read_gguf_kv(m); p = resolve(kv)
        self.assertEqual(p["identity"]["id"], "agnes_3_1_flash")
        self.assertEqual(check(p, kv), [])
        mm = find_mmproj(p, m)
        self.assertIsNotNone(mm); self.assertIn("Agnes-3.1-Flash", mm)


AGNES_PRO_KV = {
    "general.architecture": "qwen4exp",
    "qwen4exp.block_count": 56,
    "qwen4exp.embedding_length": 2560,
    "qwen4exp.expert_count": 512,
    "qwen4exp.expert_used_count": 10,
    "qwen4exp.attention.recurrent_layers": [True, True, True, False] * 14,
    "qwen4exp.ple.ngram_size": 3,
    "qwen4exp.ple.heads_per_ngram": 8,
}
AGNES_PRO_DIR = "/home/rat/models/Agnes-3.1-Pro-67G"


class TestAgnes31Pro(unittest.TestCase):
    def test_profile_backend_and_placement(self):
        from ampere.cli import pick_backend
        from ampere.vision import find_mmproj
        p = resolve(AGNES_PRO_KV)
        self.assertEqual(p["identity"]["id"], "agnes_3_1_pro")
        self.assertEqual(check(p, AGNES_PRO_KV), [])
        # 2560-dim / 512-expert qwen4exp falls back to llama.cpp (vulkan) instead of native
        self.assertEqual(pick_backend(AGNES_PRO_KV, HW), "vulkan")
        self.assertEqual(pick_backend(AGNES_KV, HW), "native")
        pl = make_plan(p, HW, UserConfig(reasoning_effort="medium"), "m")
        self.assertEqual(pl.placement["experts"], "ssd")
        self.assertEqual(pl.placement["ngram"], "ssd")
        self.assertIn("-cmoe", pl.flags); self.assertIn("--moe-cache-mib", pl.flags)
        self.assertNotIn("LLAMA_MOE_CACHE_GPU", pl.env)
        with self.assertRaises(ValueError):
            make_plan(p, HW, UserConfig(reasoning_effort="high"), "m")
        self.assertIsNone(find_mmproj(p, None))

    @unittest.skipUnless(__import__("os").path.isdir(AGNES_PRO_DIR), "Agnes-3.1-Pro-67G not present")
    def test_real_file(self):
        from ampere.splits import model_in_dir
        from ampere.profiles.registry import read_gguf_kv
        from ampere.planner.plan import gguf_sizes
        from ampere.vision import find_mmproj
        m = model_in_dir(AGNES_PRO_DIR); kv = read_gguf_kv(m); p = resolve(kv)
        self.assertEqual(p["identity"]["id"], "agnes_3_1_pro")
        self.assertEqual(check(p, kv), [])
        s = gguf_sizes(m)
        self.assertEqual(s["n_block"], 56); self.assertEqual(s["n_trunk"], 56); self.assertEqual(s["n_expert"], 512)
        mm = find_mmproj(p, m)
        self.assertIsNotNone(mm); self.assertIn("Agnes-3.1-Pro", mm)
