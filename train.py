import argparse
import os
from functools import partial

import torch
from torch.amp import autocast
from torch.utils.data import DataLoader

from e2e_visrag.config import DTYPE, get_data_root, get_model_name_or_path
from e2e_visrag.utils import End2EndFeatureDataset, collate_feature_batch
from e2e_visrag.E2EVisRAG import Qwen25VLE2EVisRAG, build_lora_config


def parse_args():
    parser = argparse.ArgumentParser(description="Train E2E-VisRAG.")
    parser.add_argument("--stage", choices=["retrieval", "end2end"], default="end2end")
    parser.add_argument("--train_index_path", default=os.path.join(get_data_root(), "train/index.jsonl"))
    parser.add_argument("--train_data_dir", default=os.path.join(get_data_root(), "train"))
    parser.add_argument("--model_name_or_path", default=get_model_name_or_path())
    parser.add_argument("--processor_name_or_path", default=None)
    parser.add_argument("--retrieval_lora_path", default=None)
    parser.add_argument("--generation_lora_path", default=None)
    parser.add_argument("--fusion_path", default=None)
    parser.add_argument("--output_dir", default="./outputs/e2e-visrag")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--lr_retrieval", type=float, default=2e-5)
    parser.add_argument("--lr_generation", type=float, default=2e-5)
    parser.add_argument("--lr_fusion", type=float, default=1e-3)
    parser.add_argument("--top_k", type=int, default=2)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    retrieval_cfg = build_lora_config(r=32, lora_alpha=32, lora_dropout=0.1)
    generation_cfg = build_lora_config(r=32, lora_alpha=32, lora_dropout=0.1)
    model = Qwen25VLE2EVisRAG(
        model_name_or_path=args.model_name_or_path,
        processor_name_or_path=args.processor_name_or_path or args.model_name_or_path,
        retrieval_lora_config=retrieval_cfg,
        generation_lora_config=generation_cfg,
        retrieval_lora_path=args.retrieval_lora_path,
        generation_lora_path=args.generation_lora_path,
        fusion_path=args.fusion_path,
        is_trainable=True,
        top_k=args.top_k,
        enable_retrieval_lora=True,
        enable_generation_lora=args.stage == "end2end",
    )

    dataset = End2EndFeatureDataset(
        index_path=args.train_index_path,
        data_root=args.train_data_dir,
        max_samples=args.max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=partial(
            collate_feature_batch,
            tokenizer=model.processor.tokenizer,
            max_seq_len=args.max_seq_len,
        ),
    )

    param_groups = []
    ret_params = [
        p for name, p in model.text_encoder.named_parameters()
        if p.requires_grad and "lora" in name and "retrieval" in name
    ]
    if ret_params:
        param_groups.append({"params": ret_params, "lr": args.lr_retrieval})
    gen_params = [
        p for name, p in model.text_encoder.named_parameters()
        if p.requires_grad and "lora" in name and "generation" in name
    ]
    if gen_params:
        param_groups.append({"params": gen_params, "lr": args.lr_generation})
    fusion_params = [p for p in model.fusion.parameters() if p.requires_grad]
    if args.stage == "end2end" and fusion_params:
        param_groups.append({"params": fusion_params, "lr": args.lr_fusion})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    step = 0
    for epoch in range(args.num_epochs):
        for batch in loader:
            vision_feats, queries, suffixes, labels, image_ids = batch
            if not vision_feats:
                continue
            labels = labels.to(model.device)
            image_ids = image_ids.to(model.device)
            mode = "retrieval" if args.stage == "retrieval" else "joint"
            with autocast(device_type=device_type, dtype=DTYPE, enabled=device_type == "cuda"):
                outputs = model(
                    mode=mode,
                    pre_extracted_feats=vision_feats,
                    texts=queries,
                    generation_texts=suffixes,
                    labels=labels,
                    batch_image_ids=image_ids,
                )
                loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            if step % args.save_steps == 0:
                model.save_pretrained(os.path.join(args.output_dir, f"checkpoint-{step}"))
            print(f"epoch={epoch + 1} step={step} loss={float(loss.detach()):.4f}")

    model.save_pretrained(os.path.join(args.output_dir, "final"))


if __name__ == "__main__":
    main()
