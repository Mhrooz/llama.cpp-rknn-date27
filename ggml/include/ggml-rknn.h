#ifndef GGML_RKNN_H
#define GGML_RKNN_H

#include "ggml.h"
#include "ggml-backend.h"
#include "rknn_api.h"
#include "rknn_matmul_api.h"



#ifdef  __cplusplus
extern "C" {
#endif

//
// backend API
//
#define DECODE_MAX_M 1

static void * ggml_backend_rknn_get_proc_address(ggml_backend_reg_t reg, const char * name) ;
GGML_BACKEND_API ggml_backend_t ggml_backend_rknn_init(void);
GGML_BACKEND_API bool ggml_backend_is_rknn(ggml_backend_t backend);
GGML_BACKEND_API void ggml_backend_rknn_set_n_threads(ggml_backend_t backend_rknn, int n_threads);

// Call this before each prefill step (is_prefill=true) or decode step
// (is_prefill=false) so the backend knows the current phase reliably,
// even for single-token prefills where ne1==1.
// Until this is called for the first time, the backend falls back to a
// ne1>1 heuristic which is reliable only during the initial warmup reserve.
GGML_BACKEND_API void ggml_backend_rknn_set_is_prefill(bool is_prefill);

// Call this to indicate warmup start/end.  During warmup, supports_op offloads
// ops matching EITHER prefill or decode patterns so all kernels get initialized.
GGML_BACKEND_API void ggml_backend_rknn_set_warmup(bool warmup);

GGML_BACKEND_API bool ggml_backend_rknn_mul_mat_range(
        ggml_backend_t backend_rknn,
        struct ggml_tensor * src_w,
        struct ggml_tensor * src_i,
        struct ggml_tensor * dst,
        int64_t row_begin,
        int64_t row_end);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rknn_reg(void);
#ifdef  __cplusplus
}
#endif

#endif // GGML_RKNN_H

