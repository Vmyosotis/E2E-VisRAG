set -euo pipefail

python train.py \
  --stage end2end \
  --train_index_path "${TRAIN_INDEX_PATH:-./data/train/index.jsonl}" \
  --train_data_dir "${TRAIN_DATA_DIR:-./data/train}" \
  --model_name_or_path "${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}" \
  --retrieval_lora_path "${RETRIEVAL_LORA_PATH:-}" \
  --output_dir "${OUTPUT_DIR:-./outputs/stage2-end2end}" \
  "$@"
