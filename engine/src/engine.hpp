// AMPERE engine C API (see engine.hip)
#pragma once
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ae_engine ae_engine;
ae_engine *   ae_load(const char * path, int ctx, double reserve_gib);  // NULL on error
int           ae_step(ae_engine * e, int tok, int want_logits);       // feeds one token; returns the argmax next token (or -1 without logits, -2 on error)
const float * ae_logits(ae_engine * e);                               // logits of the last step with want_logits
int           ae_n_vocab(ae_engine * e);
int           ae_n_past(ae_engine * e);
void          ae_reset(ae_engine * e);
void          ae_free(ae_engine * e);                                 // also saves the expert usage counts
void          ae_set_dump(ae_engine * e, void (*fn)(ae_engine *, int));
const float * ae_debug_res(ae_engine * e, float * host);
void          ae_info(ae_engine * e, double * out);
#ifdef __cplusplus
}
#endif
