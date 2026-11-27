#!/bin/bash
# The Qwen3.8-27B server used for the runs the paper's table notes mark as 27B (the separately run partitions
# and some grid designs), on one NVIDIA RTX PRO 6000 Blackwell (96 GB), port 30000.  Use it with
# --model config/models/local_sglang_27b.json.
#
# Checkpoint: https://huggingface.co/Qwen/Qwen3.8-27B (BF16).  SGLang built from source at commit 1cf2b8c
# (2026-08-19), with torch 2.13.0+cu132, transformers 5.12.1 and flashinfer-python 0.6.17.
#
# Flags follow SGLang's Qwen3.8-27B recipe for the RTX PRO 6000 (SM120), keeping only what does not change the
# output distribution: MTP speculative decoding with the checkpoint's own head (EAGLE 3/1/4) and its SM120
# companion --enable-linear-replayssm-spec, FlashInfer attention, 2048-token prefill chunks.  Not taken from the
# recipe because both change numerics: --kv-cache-dtype fp8_e4m3 and --mamba-ssm-dtype bfloat16 (float32 here).
# Context 131072, as for those runs.
#
#   MODEL_PATH=/path/to/Qwen3.8-27B PYTHON=/path/to/sglang-env/bin/python scripts/serve_qwen38_27b.sh
set -euo pipefail
: "${MODEL_PATH:?set MODEL_PATH to the downloaded checkpoint}"
PYTHON=${PYTHON:-python}
exec "$PYTHON" -m sglang.launch_server --model-path "$MODEL_PATH" \
  --served-model-name Qwen3.8-27B --host 127.0.0.1 --port 30000 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --mem-fraction-static 0.85 --context-length 131072 --sampling-backend pytorch \
  --attention-backend flashinfer --chunked-prefill-size 2048 \
  --speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec \
  --mamba-ssm-dtype float32 --mamba-full-memory-ratio 0.18
