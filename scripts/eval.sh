set -euo pipefail

python eval.py \
  --model_name_or_path "${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}" \
  --retrieval_lora_path "${RETRIEVAL_LORA_PATH:-}" \
  --generation_lora_path "${GENERATION_LORA_PATH:-}" \
  --fusion_path "${FUSION_PATH:-}" \
  "$@"
