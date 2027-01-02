// AMPERE engine C API (see engine.hip)
#pragma once
#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
#  ifdef AE_BUILD_DLL
#    define AE_API __declspec(dllexport)
#  else
#    define AE_API __declspec(dllimport)
#  endif
#else
#  define AE_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ae_engine ae_engine;
AE_API ae_engine *   ae_load(const char * path, int ctx, double reserve_gib);  // NULL on error
AE_API int           ae_step(ae_engine * e, int tok, int want_logits);       // feeds one token; returns the argmax next token (or -1 without logits, -2 on error)
AE_API const float * ae_logits(ae_engine * e);                               // logits of the last step with want_logits
AE_API int           ae_n_vocab(ae_engine * e);
AE_API int           ae_n_past(ae_engine * e);
AE_API void          ae_reset(ae_engine * e);
AE_API void          ae_free(ae_engine * e);                                 // also saves the expert usage counts
AE_API void          ae_set_dump(ae_engine * e, void (*fn)(ae_engine *, int));
AE_API const float * ae_debug_res(ae_engine * e, float * host);
AE_API void          ae_info(ae_engine * e, double * out);                    // 6 values: dense / bank / cold GiB, hot and cold experts, experts per token
// sampling: the K (<= 64) largest logits of the last step with logits, sorted, and log sum exp(logits / temp) over the vocabulary
AE_API int           ae_topk(ae_engine * e, int K, float temp, int * ids, float * logits, float * lse);
// recurrent state checkpoints in host RAM (GDN state, conv windows, PLE history, token history; KV entries are append-only)
AE_API int           ae_state_save(ae_engine * e, int slot);
AE_API int           ae_state_load(ae_engine * e, int slot);   // -1 if the slot is empty
AE_API int           ae_state_drop(ae_engine * e, int slot);   // frees a checkpoint (ids 0..4095)
AE_API int           ae_n_ctx(ae_engine * e);
// images: the next prompt has one at cache positions pos .. pos + gw * gh - 1 of the active slot; emb [gw * gh][n_embd] (copied) are the
// vision encoder's rows, top to bottom, gw per line. Call it before those positions are fed, in order of position; their tokens (the
// model's image token id) and at least 3 text tokens after them go through ae_batch. Images from pos on are forgotten first; emb = NULL:
// only that. Checkpoints and slots keep their images. 0 on success
AE_API int           ae_image(ae_engine * e, int pos, int gw, int gh, const float * emb);
AE_API int           ae_n_embd(ae_engine * e);
AE_API int           ae_n_slots(ae_engine * e);
AE_API int           ae_slot_select(ae_engine * e, int slot);  // 0 on success, -1 on error
// batched path: n tokens in one pass (prompt prefill, draft verification); logits for the last n_out (<= 16) tokens.
// Returns the arg-max after the last token (-1 if n_out == 0, -2 on error). ae_batch_max: the largest n (AE_UBATCH).
AE_API int           ae_batch(ae_engine * e, const int * toks, int n, int n_out);
AE_API int           ae_batch_max(ae_engine * e);
// prompt tokens processed by ae_batch since the load, fractional while a batch runs. The one call that another thread may make meanwhile.
AE_API double        ae_progress(ae_engine * e);
AE_API int           ae_batch_argmax(ae_engine * e, int * out);   // arg-max of each of the n_out rows; returns n_out
AE_API int           ae_batch_select(ae_engine * e, int i);       // make row i the logits ae_logits / ae_topk read
// draft verification in one megakernel launch: n (<= ae_verify_max) tokens, out[i] = arg-max after toks[i]; every
// row's logits stay readable (ae_verify_select). Then ae_accept(m) keeps toks[0..m) (1 <= m <= n); nothing is undone.
AE_API int           ae_verify(ae_engine * e, const int * toks, int n, int * out);
AE_API int           ae_accept(ae_engine * e, int m);
AE_API int           ae_verify_max(ae_engine * e);                 // TMAX, or the wide (batched) path's width (AE_WIDE_VERIFY)
AE_API void          ae_wide_stats(ae_engine * e, double * out);   // wide verifies, ms, replays, replay ms
AE_API int           ae_verify_select(ae_engine * e, int i);
AE_API void          ae_stats(ae_engine * e, double * out);    // expert hits, misses, promotions, steps, bank experts, cold experts
AE_API int           ae_timing(ae_engine * e, double * out, int n);   // launch timing in ms, see engine.hip
AE_API int           ae_pci_bus_id(ae_engine * e, char * buf, int n);  // "0000:03:00.0"
// DFlash2 drafts (AE_DFLASH2=draft.gguf at ae_load): up to n_max (<= ae_draft_max) tokens after anchor, the sampled
// token at position ae_n_past (not consumed yet). Returns how many were written to out (n_max = 0: only update the
// draft's KV with the positions consumed since the last call), -2 on error.
AE_API int           ae_draft(ae_engine * e, int anchor, int n_max, int * out);
AE_API int           ae_draft_max(ae_engine * e);                        // 0 without a draft
AE_API void          ae_draft_stats(ae_engine * e, double * out);       // draft launches, their total ms
AE_API int           ae_draft_lattice(ae_engine * e, float * out, int n);   // the last lattice rows (debug)
// Diffusion Draft Tree (DDTree) + TreeWY verification (up to WMAX = 8 nodes):
// ae_draft_tree fills toks[0..n-1] (toks[0] = anchor) and parents[0..n-1] (parents[0] = -1, parents[i] < i), returning n.
// ae_verify_tree verifies the tree in one persistent megakernel launch and writes per-node argmaxes to out[0..n-1].
// ae_accept_tree commits the accepted node path[0..m-1] (path[0] == 0, strictly increasing) into KV, DFlash2 ring, GDN & PLE.
AE_API int           ae_draft_tree(ae_engine * e, int anchor, int max_nodes, int * toks, int * parents);
AE_API int           ae_verify_tree(ae_engine * e, const int * toks, const int * parents, int n, int * out);
AE_API int           ae_accept_tree(ae_engine * e, const int * path, int m);
#ifdef __cplusplus
}
#endif
