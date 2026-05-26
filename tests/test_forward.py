import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description="Optional full model smoke test.")
    parser.add_argument(
        "--model_name_or_path",
        default=os.environ.get("MODEL_NAME_OR_PATH", "Qwen/Qwen2.5-VL-3B-Instruct"),
    )
    parser.add_argument("--skip_download", action="store_true")
    args = parser.parse_args()

    if args.skip_download:
        print("Skipping full forward test.")
        return

    from e2e_visrag.E2EVisRAG import Qwen25VLE2EVisRAG, build_lora_config

    model = Qwen25VLE2EVisRAG(
        model_name_or_path=args.model_name_or_path,
        processor_name_or_path=args.model_name_or_path,
        retrieval_lora_config=build_lora_config(r=4, lora_alpha=8),
        generation_lora_config=build_lora_config(r=4, lora_alpha=8),
        is_trainable=False,
        top_k=1,
        device_map="auto",
    )
    print(type(model).__name__)


if __name__ == "__main__":
    main()
