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
