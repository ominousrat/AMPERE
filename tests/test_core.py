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
        self.assertIn("LLAMA_MOE_CACHE_GPU", make_plan(p, ok, UserConfig(ctx=4096, backend="hip"), "m").env)   # ROCm_HostW (rocm branch)
        self.assertNotIn("LLAMA_MOE_CACHE_GPU", make_plan(p, ok, UserConfig(ctx=4096, backend="cpu"), "m").env)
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

class Rocm(unittest.TestCase):
    def test_hip_gets_gpu_mode_and_a_smaller_bank(self):
        p = load_profiles()["qwen4_35b_a3b"]
        hw = Hardware("t", 16.0, 1.0, 31.9, 20.0, 8, False, 8192, "", [], gtt_total_gib=15.2)
        vk = make_plan(p, hw, UserConfig(backend="vulkan"), "m"); hip = make_plan(p, hw, UserConfig(backend="hip"), "m")
        self.assertEqual(hip.env.get("LLAMA_MOE_CACHE_GPU"), "1")
        self.assertIn(vk.cache_mib - hip.cache_mib, (256, 512))   # 0.40 GiB on the 256 MiB grid
        self.assertEqual(hip.env["HIP_VISIBLE_DEVICES"], "0")
