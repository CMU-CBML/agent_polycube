#!/bin/bash
# The model server behind the paper's results: Qwen3.8-Flash-Next (NVFP4) on one NVIDIA RTX PRO 6000 Blackwell
# (96 GB), served by SGLang on port 30001, as config/cad.json and config/organic.json expect.
#
# Checkpoint: https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4 (NVIDIA's NVFP4 quantization of
# Qwen/Qwen3.8-Flash-Next).  SGLang built from source at commit 4ccff14 (2026-09-07), with torch 2.13.0+cu132,
# transformers 5.12.1 and flashinfer-python 0.6.17; NVIDIA driver 595.99.02.
#
# Flags follow SGLang's recipe "NVFP4 (NVDA) - Low Latency" for the RTX PRO 6000 (cookbook Qwen3.8-Flash-Next).
# Changed from the recipe: 2 running requests / 12 mamba slots instead of 16 / 48, which only splits memory
# (with 16 / 48 the KV pool is too small for one 204,800-token gridder request).  Added for the agent, none of
# which changes the model's output distribution: the tool-call and reasoning parsers, the checkpoint's own chat
# template, the pytorch sampling backend, the served name and port, a long watchdog for the first compile.
# --ple-offload-embedding keeps the 47.7 GiB FP8 n-gram table in pinned host memory: keep >= 64 GB RAM free.
#
#   MODEL_PATH=/path/to/Qwen3.8-Flash-Next-NVFP4 PYTHON=/path/to/sglang-env/bin/python scripts/serve_qwen38_flash_next.sh
set -euo pipefail
: "${MODEL_PATH:?set MODEL_PATH to the downloaded checkpoint}"
PYTHON=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
export TOKENIZERS_PARALLELISM=false
exec "$PYTHON" -m sglang.launch_server --model-path "$MODEL_PATH" \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 --host 127.0.0.1 --port 30001 --tp 1 \
  --fp4-gemm-backend flashinfer_cutlass --moe-runner-backend flashinfer_cutlass \
  --page-size 64 --mamba-track-interval 64 --chunked-prefill-size 4096 --context-length 262144 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --mamba-radix-cache-strategy extra_buffer_lazy --max-running-requests 2 --max-mamba-cache-size 12 \
  --mamba-ssm-dtype bfloat16 --mem-fraction-static 0.96 --ple-offload-embedding \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --chat-template "$MODEL_PATH/chat_template.jinja" \
  --sampling-backend pytorch --watchdog-timeout 1800
