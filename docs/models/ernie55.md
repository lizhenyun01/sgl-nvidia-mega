# ERNIE 5.5 Flash (MXFP4)

| GPU | Tensor parallel | Coverage |
| --- | --- | --- |
| GB300 (SM103); SM100 | 4 (model, attention and MoE TP all equal to 4) | Captured decode and target-verify steps up to 16 rows (`Ernie5_5_MoeForCausalLM`, `Ernie5_5_MoeForCausalLMDSpark`, `Ernie5_5_MoeForCausalLMNextN`) with `--attention-backend ernie55`, `--kv-cache-dtype fp8_e4m3`, `--page-size 256` |

The ERNIE 5.5 Flash plugin (`sgl_nvidia_mega/ernie55`) accelerates small-batch
decode and speculative verification on Blackwell (SM100/SM103) using `halops==0.2.0`
and its `sm103/` HCA/MLA attention and Lamport combine-push kernels. It requires the
paired SGLang ERNIE 5.5 low-latency binding (`ernie55_low_latency_binding.py`).

## Launch

4 x GB300 with DSpark speculative decoding:

```bash
python -m sglang.launch_server \
  --model-path baidu/ERNIE-5.5-Flash-Preview \
  --tp-size 4 \
  --quantization fp8 \
  --bf16-gemm-backend torch \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path baidu/ERNIE-5.5-Flash-Preview \
  --speculative-dspark-block-size 5 \
  --max-running-requests 1 \
  --cuda-graph-max-bs-decode 1 \
  --mem-fraction-static 0.8 \
  --context-length 131072 \
  --trust-remote-code \
  --enable-nvidia-megakernel
```

When `--enable-nvidia-megakernel` is admitted for ERNIE 5.5 Flash, the plugin sets
`SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=True` and `SGLANG_SPEC_TP_SYNC=rng` if
left unset.

HCA (`swapab_combine_push`) and MLA (`all_gather_push_with_timeout`) NVLink waits
propagate SGLang's build deadline (`BuildContext.deadline_s`) and fail-stop on
expiry. Cross-GPU waits inside the external `halops==0.2.0` kernels
(`mega_ll_moe`, `fused_all_reduce_mhc`) rely on future HALOps timeout support.

## Tests

The E2E tests (`test/e2e/ci_models.yaml` key `ernie55`, label
`run-ci-sglang:ernie55`) run on 4 x GB300 against `baidu/ERNIE-5.5-Flash-Preview`
(overridable via `SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH`):

- `test_ernie55_acc.py`: paired greedy GSM8K and 13K passkey retrieval against native SGLang under real speculative acceptance.
- `test_ernie55_perf.py`: paired decode throughput against native SGLang via `benchmark/static_table.py` with fixed simulated acceptance on both arms.
