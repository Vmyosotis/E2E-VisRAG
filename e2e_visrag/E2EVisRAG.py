import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import functional as F

from .config import (
    DEFAULT_TEMPERATURE,
    DTYPE,
    MAX_VISION_TOKEN_NUM,
    get_model_name_or_path,
)
from .differentiable_topk import DifferentiableTopKSelector
from .gated_fusion import GatedResidualFusion
from .losses import ColbertLoss, colbert_maxsim


def _optional_imports():
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor
    except ImportError as exc:
        raise ImportError(
            "Install optional model dependencies with: "
            "pip install transformers peft accelerate qwen-vl-utils"
        ) from exc
    return LoraConfig, PeftModel, get_peft_model, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor


def build_lora_config(
    is_vision: bool = False,
    r: int = 32,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    bias: str = "none",
    init_lora_weights: str = "gaussian",
):
    """Create a PEFT LoRA config for Qwen2.5-VL modules."""
    LoraConfig, _, _, _, _ = _optional_imports()
    if is_vision:
        target_modules = ["qkv", "proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    else:
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type="FEATURE_EXTRACTION",
        target_modules=target_modules,
        init_lora_weights=init_lora_weights,
    )


class Qwen25VLE2EVisRAG(nn.Module):
    """End-to-end VisRAG model with dual LoRA adapters.

    The model keeps the vision encoder and LM head frozen, trains a retrieval
    LoRA adapter, a generation LoRA adapter, and the gated residual fusion
    module. It supports random LoRA initialization; pretrained weights are not
    required by this codebase.
    """

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        processor_name_or_path: Optional[str] = None,
        retrieval_lora_config: Optional[Any] = None,
        generation_lora_config: Optional[Any] = None,
        retrieval_lora_path: Optional[str] = None,
        generation_lora_path: Optional[str] = None,
        fusion_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: torch.dtype = DTYPE,
        is_trainable: bool = False,
        use_gradient_checkpointing: bool = True,
        attn_implementation: Optional[str] = None,
        trust_remote_code: bool = True,
        query_augmentation_token: str = "<|endoftext|>",
        n_augmentation_tokens: int = 10,
        query_prefix: str = "query:\n",
        enable_retrieval_lora: bool = True,
        enable_generation_lora: bool = True,
        top_k: int = 5,
        lambda_retrieval: float = 0.1,
        lambda_generation: float = 1.0,
        device_map: Optional[Union[str, Dict[str, Any]]] = None,
    ):
        super().__init__()
        (
            _,
            PeftModel,
            get_peft_model,
            Qwen2_5_VLForConditionalGeneration,
            Qwen2_5_VLProcessor,
        ) = _optional_imports()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.is_trainable = is_trainable
        self.query_augmentation_token = query_augmentation_token
        self.n_augmentation_tokens = n_augmentation_tokens
        self.query_prefix = query_prefix
        self.lambda_retrieval = lambda_retrieval
        self.lambda_generation = lambda_generation
        self.enable_retrieval_lora = enable_retrieval_lora
        self.enable_generation_lora = enable_generation_lora
        self.top_k = top_k
        self.global_step = 0
        self.total_steps = 1
        self._current_adapter: Optional[str] = None

        model_name_or_path = model_name_or_path or get_model_name_or_path()
        processor_name_or_path = processor_name_or_path or model_name_or_path

        self.processor = Qwen2_5_VLProcessor.from_pretrained(
            processor_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        self._configure_processor()
        self.pad_token_id = self.processor.tokenizer.pad_token_id or 0

        model_kwargs = {
            "trust_remote_code": trust_remote_code,
            "torch_dtype": dtype,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation
        if device_map is not None:
            model_kwargs["device_map"] = device_map

        try:
            full_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                **model_kwargs,
            )
        except TypeError:
            model_kwargs["dtype"] = model_kwargs.pop("torch_dtype")
            full_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name_or_path,
                **model_kwargs,
            )

        self.vision_encoder = full_model.model.visual
        self._spatial_merge_size = getattr(self.vision_encoder, "spatial_merge_size", 2)
        backbone = full_model.model.language_model

        if enable_retrieval_lora:
            if retrieval_lora_path and os.path.isdir(retrieval_lora_path):
                backbone = PeftModel.from_pretrained(
                    backbone,
                    retrieval_lora_path,
                    adapter_name="retrieval",
                )
            else:
                retrieval_lora_config = retrieval_lora_config or build_lora_config()
                backbone = get_peft_model(
                    backbone,
                    retrieval_lora_config,
                    adapter_name="retrieval",
                )

        if enable_generation_lora:
            generation_lora_config = generation_lora_config or build_lora_config()
            if enable_retrieval_lora:
                if generation_lora_path and os.path.isdir(generation_lora_path):
                    backbone.load_adapter(generation_lora_path, adapter_name="generation")
                else:
                    backbone.add_adapter("generation", generation_lora_config)
            elif generation_lora_path and os.path.isdir(generation_lora_path):
                backbone = PeftModel.from_pretrained(
                    backbone,
                    generation_lora_path,
                    adapter_name="generation",
                )
            else:
                backbone = get_peft_model(
                    backbone,
                    generation_lora_config,
                    adapter_name="generation",
                )

        if enable_retrieval_lora or enable_generation_lora:
            default_adapter = "generation" if enable_generation_lora else "retrieval"
            backbone.set_adapter(default_adapter)
            self._current_adapter = default_adapter

        self.text_encoder = backbone
        self.lm_head = full_model.lm_head
        self.vocab_size = full_model.config.text_config.vocab_size
        self._rope_ref = full_model.model
        self.image_token_id = full_model.config.image_token_id
        self.vision_start_token_id = full_model.config.vision_start_token_id
        self.vision_end_token_id = full_model.config.vision_end_token_id

        hidden_size = full_model.config.text_config.hidden_size
        del full_model

        self.fusion = GatedResidualFusion(hidden_size, dtype=dtype)
        if fusion_path and os.path.isfile(fusion_path):
            state = torch.load(fusion_path, map_location="cpu")
            self.fusion.load_state_dict(state, strict=False)

        self.topk_selector = DifferentiableTopKSelector()
        self.colbert_loss = ColbertLoss(
            temperature=DEFAULT_TEMPERATURE,
            normalize_scores=True,
            pos_aware_negative_filtering=True,
        )

        self._setup_training_mode(is_trainable, use_gradient_checkpointing)
        if device_map is None:
            self.to(self.device)

    def _configure_processor(self) -> None:
        image_processor = self.processor.image_processor
        image_processor.max_pixels = MAX_VISION_TOKEN_NUM * 28 * 28
        if hasattr(image_processor, "size"):
            if isinstance(image_processor.size, dict):
                image_processor.size["longest_edge"] = image_processor.max_pixels
            else:
                image_processor.size = {"longest_edge": image_processor.max_pixels}

    def _setup_training_mode(
        self,
        is_trainable: bool,
        use_gradient_checkpointing: bool,
    ) -> None:
        self.vision_encoder.eval()
        for param in self.vision_encoder.parameters():
            param.requires_grad = False

        self.lm_head.eval()
        for param in self.lm_head.parameters():
            param.requires_grad = False

        if is_trainable:
            self.text_encoder.train()
            for name, param in self.text_encoder.named_parameters():
                param.requires_grad = "lora" in name
            self.fusion.train()
            for param in self.fusion.parameters():
                param.requires_grad = True
            if use_gradient_checkpointing:
                self._enable_gradient_checkpointing()
        else:
            self.text_encoder.eval()
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            self.fusion.eval()
            for param in self.fusion.parameters():
                param.requires_grad = False

    def _enable_gradient_checkpointing(self) -> None:
        if hasattr(self.text_encoder, "enable_input_require_grads"):
            self.text_encoder.enable_input_require_grads()
        if hasattr(self.text_encoder, "config"):
            self.text_encoder.config.use_cache = False
        if hasattr(self.text_encoder, "gradient_checkpointing_enable"):
            try:
                self.text_encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.text_encoder.gradient_checkpointing_enable()

    def swap_to_retrieval(self) -> None:
        if self._current_adapter == "retrieval":
            return
        if hasattr(self.text_encoder, "peft_config") and "retrieval" in self.text_encoder.peft_config:
            self.text_encoder.set_adapter("retrieval")
            self._current_adapter = "retrieval"

    def swap_to_generation(self) -> None:
        if self._current_adapter == "generation":
            return
        if hasattr(self.text_encoder, "peft_config") and "generation" in self.text_encoder.peft_config:
            self.text_encoder.set_adapter("generation")
            self._current_adapter = "generation"

    def normalize_features(
        self,
        features: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            features = features * attention_mask.unsqueeze(-1)
        return F.normalize(features, p=2, dim=-1)

    @torch.no_grad()
    def pre_extract_vision_features(self, images: List[Any]) -> Dict[str, Any]:
        if not images:
            raise ValueError("images must be a non-empty list")

        vision_start = self.processor.tokenizer.decode([self.vision_start_token_id])
        vision_end = self.processor.tokenizer.decode([self.vision_end_token_id])
        texts = [
            f"{vision_start}{self.processor.image_token}{vision_end}"
            for _ in images
        ]
        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(self.device)
        pixel_values = inputs["pixel_values"].to(self.vision_encoder.dtype)
        image_grid_thw = inputs["image_grid_thw"]
        image_embeds = self.vision_encoder(pixel_values, grid_thw=image_grid_thw)

        merge_area = self._spatial_merge_size ** 2
        split_sizes = [int(v) for v in (image_grid_thw.prod(-1) // merge_area).tolist()]
        image_embeds = torch.cat(torch.split(image_embeds, split_sizes), dim=0)
        return {
            "image_embeds": image_embeds.to(self.dtype),
            "split_sizes": split_sizes,
            "image_grid_thw": image_grid_thw,
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }

    def pad_pre_extracted_features(
        self,
        feats_list: Union[Dict[str, Any], List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        if isinstance(feats_list, dict):
            feats_list = [feats_list]
        if not feats_list:
            raise ValueError("feats_list must not be empty")

        device = self.device
        image_embeds = torch.cat([f["image_embeds"] for f in feats_list], dim=0).to(device)
        split_sizes: List[int] = []
        grids = []
        ids_list = []
        masks_list = []

        for feats in feats_list:
            split_sizes.extend([int(v) for v in feats["split_sizes"]])
            if feats.get("image_grid_thw") is not None:
                grids.append(feats["image_grid_thw"])
            for row_idx in range(feats["input_ids"].shape[0]):
                row_ids = feats["input_ids"][row_idx].to(device)
                row_mask = feats["attention_mask"][row_idx].to(device)
                valid = row_mask.bool()
                ids_list.append(row_ids[valid])
                masks_list.append(torch.ones(int(valid.sum().item()), dtype=row_mask.dtype, device=device))

        max_len = max(row.shape[0] for row in ids_list)
        padded_ids = []
        padded_masks = []
        for row_ids, row_mask in zip(ids_list, masks_list):
            pad_len = max_len - row_ids.shape[0]
            if pad_len > 0:
                row_ids = torch.cat(
                    [
                        row_ids,
                        torch.full(
                            (pad_len,),
                            self.pad_token_id,
                            dtype=row_ids.dtype,
                            device=device,
                        ),
                    ]
                )
                row_mask = torch.cat(
                    [
                        row_mask,
                        torch.zeros(pad_len, dtype=row_mask.dtype, device=device),
                    ]
                )
            padded_ids.append(row_ids)
            padded_masks.append(row_mask)

        image_grid_thw = torch.cat(grids, dim=0).to(device) if grids else None
        return {
            "image_embeds": image_embeds,
            "split_sizes": split_sizes,
            "image_grid_thw": image_grid_thw,
            "input_ids": torch.stack(padded_ids),
            "attention_mask": torch.stack(padded_masks),
        }

    def _inject_vision_features(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        image_embeds: torch.Tensor,
    ) -> torch.Tensor:
        image_mask = input_ids == self.image_token_id
        if int(image_mask.sum().item()) != image_embeds.shape[0]:
            raise ValueError(
                "The number of image tokens does not match image embeddings: "
                f"{int(image_mask.sum().item())} vs {image_embeds.shape[0]}"
            )
        expanded = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
        return inputs_embeds.masked_scatter(expanded, image_embeds)

    def _get_rope_position_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._rope_ref.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )

    def _prepare_vision_inputs(
        self,
        images: Optional[List[Any]],
        pre_extracted_feats: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]],
    ) -> Dict[str, Any]:
        if images is None and pre_extracted_feats is None:
            raise ValueError("Provide images or pre_extracted_feats")
        if pre_extracted_feats is None:
            pre_extracted_feats = self.pre_extract_vision_features(images or [])
        feats = self.pad_pre_extracted_features(pre_extracted_feats)
        position_ids, rope_deltas = self._get_rope_position_ids(
            feats["input_ids"],
            feats["attention_mask"],
            feats["image_grid_thw"],
        )
        feats["position_ids"] = position_ids
        feats["rope_deltas"] = rope_deltas
        return feats

    def encode_images(
        self,
        images: Optional[List[Any]] = None,
        pre_extracted_feats: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        return_mask: bool = True,
        return_position_ids: bool = True,
        return_raw_feats: bool = True,
        return_orig_feats: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        vis_inputs = self._prepare_vision_inputs(images, pre_extracted_feats)
        self.swap_to_retrieval()

        input_ids = vis_inputs["input_ids"]
        attention_mask = vis_inputs["attention_mask"]
        inputs_embeds = self.text_encoder.get_input_embeddings()(input_ids)
        inputs_embeds = self._inject_vision_features(
            inputs_embeds,
            input_ids,
            vis_inputs["image_embeds"],
        )
        if self.is_trainable and not inputs_embeds.requires_grad:
            inputs_embeds.requires_grad_(True)

        image_token_mask = input_ids == self.image_token_id
        batch_size, _, hidden_size = inputs_embeds.shape

        orig_rows = [inputs_embeds[i][image_token_mask[i]].detach() for i in range(batch_size)]
        max_len = max(row.shape[0] for row in orig_rows)
        original = torch.zeros(batch_size, max_len, hidden_size, dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        for i, row in enumerate(orig_rows):
            original[i, : row.shape[0]] = row

        with torch.set_grad_enabled(self.is_trainable and self.enable_retrieval_lora):
            outputs = self.text_encoder(
                input_ids=None,
                position_ids=vis_inputs["position_ids"],
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
            )

        hidden = outputs.last_hidden_state
        raw = torch.zeros(batch_size, max_len, hidden_size, dtype=hidden.dtype, device=hidden.device)
        pure_mask = torch.zeros(batch_size, max_len, dtype=attention_mask.dtype, device=hidden.device)
        position_ids = torch.ones(3, batch_size, max_len, dtype=vis_inputs["position_ids"].dtype, device=hidden.device)
        for i in range(batch_size):
            row = hidden[i][image_token_mask[i]]
            raw[i, : row.shape[0]] = row
            pure_mask[i, : row.shape[0]] = 1
            pos = vis_inputs["position_ids"][:, i, image_token_mask[i]]
            position_ids[:, i, : pos.shape[1]] = pos

        normalized = self.normalize_features(raw, pure_mask)
        self.swap_to_generation()

        result: List[Any] = [normalized]
        if return_raw_feats:
            result.append(raw)
        if return_mask:
            result.append(pure_mask)
        if return_position_ids:
            result.append(position_ids)
        if return_orig_feats:
            result.append(original)
        return tuple(result) if len(result) > 1 else result[0]

    def encode_texts(
        self,
        texts: List[str],
        return_mask: bool = True,
        max_seq_len: int = 512,
        return_raw_feats: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        if not texts:
            raise ValueError("texts must be non-empty")
        aug = self.query_augmentation_token * self.n_augmentation_tokens
        augmented = [f"{self.query_prefix}{text}{aug}" for text in texts]
        inputs = self.processor(
            text=augmented,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        ).to(self.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        position_ids, _ = self._get_rope_position_ids(input_ids, attention_mask, None)

        self.swap_to_retrieval()
        inputs_embeds = self.text_encoder.get_input_embeddings()(input_ids)
        if self.is_trainable and not inputs_embeds.requires_grad:
            inputs_embeds.requires_grad_(True)
        with torch.set_grad_enabled(self.is_trainable and self.enable_retrieval_lora):
            outputs = self.text_encoder(
                input_ids=None,
                position_ids=position_ids,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
            )
        raw = outputs.last_hidden_state
        normalized = self.normalize_features(raw, attention_mask)
        self.swap_to_generation()

        if return_raw_feats:
            return (normalized, raw, attention_mask) if return_mask else (normalized, raw)
        return (normalized, attention_mask) if return_mask else normalized

    def _compute_lm_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, self.vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def _build_generation_inputs(
        self,
        retrieved_feats: torch.Tensor,
        retrieved_masks: torch.Tensor,
        generation_texts: List[str],
        labels: Optional[torch.Tensor] = None,
        system_prompt: Optional[str] = None,
        retrieved_position_ids: Optional[torch.Tensor] = None,
        original_vis_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if original_vis_feats is not None:
            retrieved_feats = self.fusion(original_vis_feats, retrieved_feats)

        batch_size = retrieved_feats.shape[0]
        device = retrieved_feats.device
        user_header = "<|im_start|>user\n"
        if system_prompt:
            prefix = f"<|im_start|>system\n{system_prompt}<|im_end|>\n{user_header}"
        else:
            prefix = user_header
        suffix_texts = [
            text[len(user_header) :] if text.startswith(user_header) else text
            for text in generation_texts
        ]

        prefix_inputs = self.processor.tokenizer(
            [prefix] * batch_size,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(device)
        suffix_inputs = self.processor.tokenizer(
            suffix_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=False,
        ).to(device)

        embedding = self.text_encoder.get_input_embeddings()
        prefix_embeds = embedding(prefix_inputs["input_ids"])
        suffix_embeds = embedding(suffix_inputs["input_ids"])
        inputs_embeds = torch.cat([prefix_embeds, retrieved_feats, suffix_embeds], dim=1)
        attention_mask = torch.cat(
            [
                prefix_inputs["attention_mask"],
                retrieved_masks.to(prefix_inputs["attention_mask"].dtype),
                suffix_inputs["attention_mask"],
            ],
            dim=1,
        )

        prefix_len = prefix_embeds.shape[1]
        retrieved_len = retrieved_feats.shape[1]
        suffix_len = suffix_embeds.shape[1]
        if retrieved_position_ids is not None:
            prefix_pos = torch.arange(prefix_len, device=device).view(1, 1, -1).expand(3, batch_size, -1)
            ret_pos = retrieved_position_ids + prefix_len
            ret_pos = ret_pos.masked_fill(retrieved_masks.unsqueeze(0) == 0, 1)
            suffix_start = int(ret_pos.max().item()) + 1
            suffix_pos = (
                torch.arange(suffix_len, device=device).view(1, 1, -1).expand(3, batch_size, -1)
                + suffix_start
            )
            position_ids = torch.cat([prefix_pos, ret_pos, suffix_pos], dim=-1)
        else:
            position_ids = attention_mask.long().cumsum(dim=-1) - 1
            position_ids = position_ids.masked_fill(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        labels_full = None
        if labels is not None:
            prefix_ignore = torch.full(
                (batch_size, prefix_len),
                -100,
                dtype=labels.dtype,
                device=device,
            )
            retrieval_ignore = torch.full(
                (batch_size, retrieved_len),
                -100,
                dtype=labels.dtype,
                device=device,
            )
            labels_full = torch.cat([prefix_ignore, retrieval_ignore, labels.to(device)], dim=1)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "labels": labels_full,
        }

    def _generation_step_from_retrieval(
        self,
        retrieved_feats: torch.Tensor,
        retrieved_masks: torch.Tensor,
        generation_texts: List[str],
        labels: Optional[torch.Tensor] = None,
        system_prompt: Optional[str] = None,
        retrieved_position_ids: Optional[torch.Tensor] = None,
        original_vis_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        self.swap_to_generation()
        inputs = self._build_generation_inputs(
            retrieved_feats=retrieved_feats,
            retrieved_masks=retrieved_masks,
            generation_texts=generation_texts,
            labels=labels,
            system_prompt=system_prompt,
            retrieved_position_ids=retrieved_position_ids,
            original_vis_feats=original_vis_feats,
        )
        with torch.set_grad_enabled(self.is_trainable and self.enable_generation_lora):
            outputs = self.text_encoder(
                input_ids=None,
                inputs_embeds=inputs["inputs_embeds"],
                attention_mask=inputs["attention_mask"],
                position_ids=inputs["position_ids"],
            )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = self._compute_lm_loss(logits, inputs["labels"]) if inputs["labels"] is not None else None
        return {"loss": loss, "logits": logits}

    def _stop_token_ids(self) -> List[int]:
        ids = []
        eos = self.processor.tokenizer.eos_token_id
        if isinstance(eos, int):
            ids.append(eos)
        elif eos:
            ids.extend(int(item) for item in eos)
        im_end = self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            ids.append(im_end)
        return sorted(set(ids))

    @torch.no_grad()
    def retrieve_from_precomputed_vision(
        self,
        query: str,
        pre_extracted_feats: Union[Dict[str, Any], List[Dict[str, Any]]],
        top_k: Optional[int] = None,
        topk_temperature: float = 0.01,
    ) -> Dict[str, Any]:
        """Encode a query and pre-extracted visual features, then select Top-K."""
        img_norm, img_raw, img_mask, img_pos, img_orig = self.encode_images(
            pre_extracted_feats=pre_extracted_feats,
            return_raw_feats=True,
            return_mask=True,
            return_position_ids=True,
            return_orig_feats=True,
        )
        txt_norm, txt_mask = self.encode_texts(
            [query],
            return_mask=True,
            return_raw_feats=False,
        )
        scores, patch_scores = colbert_maxsim(txt_norm, txt_mask, img_norm, img_mask)
        ret_feats, ret_masks, topk_idx, ret_pos, selected_orig = self.topk_selector(
            scores=scores,
            doc_features=img_raw,
            doc_mask=img_mask,
            top_k=top_k or self.top_k,
            position_ids=img_pos,
            original_features=img_orig,
            temperature=topk_temperature,
        )
        return {
            "retrieved_feats": ret_feats,
            "retrieved_masks": ret_masks,
            "retrieved_position_ids": ret_pos,
            "original_vis_feats": selected_orig,
            "topk_idx": topk_idx,
            "scores": scores,
            "patch_scores": patch_scores,
        }

    @torch.no_grad()
    def generate_from_retrieval(
        self,
        query: str,
        retrieved_feats: torch.Tensor,
        retrieved_masks: torch.Tensor,
        retrieved_position_ids: Optional[torch.Tensor] = None,
        original_vis_feats: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate an answer from already selected visual features."""
        self.swap_to_generation()
        prompt = f"{query}<|im_end|>\n<|im_start|>assistant\n"
        inputs = self._build_generation_inputs(
            retrieved_feats=retrieved_feats,
            retrieved_masks=retrieved_masks,
            generation_texts=[prompt],
            system_prompt=system_prompt,
            retrieved_position_ids=retrieved_position_ids,
            original_vis_feats=original_vis_feats,
        )

        input_embeds = inputs["inputs_embeds"]
        attention_mask = inputs["attention_mask"]
        position_ids = inputs["position_ids"]
        stop_ids = set(self._stop_token_ids())
        generated = []

        for _ in range(max_new_tokens):
            outputs = self.text_encoder(
                input_ids=None,
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
            logits = self.lm_head(outputs.last_hidden_state[:, -1, :])
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            token_id = int(next_token.item())
            if token_id in stop_ids:
                break
            generated.append(next_token)

            next_embed = self.text_encoder.get_input_embeddings()(next_token)
            input_embeds = torch.cat([input_embeds, next_embed], dim=1)
            attention_mask = torch.cat(
                [
                    attention_mask,
                    torch.ones(
                        attention_mask.shape[0],
                        1,
                        dtype=attention_mask.dtype,
                        device=attention_mask.device,
                    ),
                ],
                dim=1,
            )
            next_pos = position_ids.amax(dim=-1, keepdim=True) + 1
            position_ids = torch.cat([position_ids, next_pos], dim=-1)

        if not generated:
            return ""
        token_ids = torch.cat(generated, dim=1)[0]
        return self.processor.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        ).strip()

    @torch.no_grad()
    def generate_answer(
        self,
        query: str,
        pre_extracted_feats: Union[Dict[str, Any], List[Dict[str, Any]]],
        top_k: Optional[int] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        topk_temperature: float = 0.01,
        system_prompt: Optional[str] = None,
        return_details: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """Run the full inference path: retrieval Top-K followed by generation."""
        retrieval = self.retrieve_from_precomputed_vision(
            query=query,
            pre_extracted_feats=pre_extracted_feats,
            top_k=top_k,
            topk_temperature=topk_temperature,
        )
        answer = self.generate_from_retrieval(
            query=query,
            retrieved_feats=retrieval["retrieved_feats"],
            retrieved_masks=retrieval["retrieved_masks"],
            retrieved_position_ids=retrieval["retrieved_position_ids"],
            original_vis_feats=retrieval["original_vis_feats"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            system_prompt=system_prompt,
        )
        if not return_details:
            return answer
        return {
            "answer": answer,
            "topk_idx": retrieval["topk_idx"],
            "scores": retrieval["scores"],
            "patch_scores": retrieval["patch_scores"],
        }

    def forward(
        self,
        mode: str = "joint",
        images: Optional[List[Any]] = None,
        pre_extracted_feats: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
        texts: Optional[List[str]] = None,
        generation_texts: Optional[List[str]] = None,
        labels: Optional[torch.Tensor] = None,
        batch_image_ids: Optional[torch.Tensor] = None,
        hard_negative_ratio: Optional[float] = None,
        hard_negative_k: Optional[int] = None,
        topk_temperature: float = 0.1,
        top_k: Optional[int] = None,
        system_prompt: Optional[str] = None,
        retrieved_feats: Optional[torch.Tensor] = None,
        retrieved_masks: Optional[torch.Tensor] = None,
        retrieved_position_ids: Optional[torch.Tensor] = None,
        original_vis_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if mode == "generation":
            if retrieved_feats is None or retrieved_masks is None:
                raise ValueError("generation mode requires retrieved_feats and retrieved_masks")
            gen = self._generation_step_from_retrieval(
                retrieved_feats,
                retrieved_masks,
                generation_texts or ["" for _ in range(retrieved_feats.shape[0])],
                labels=labels,
                system_prompt=system_prompt,
                retrieved_position_ids=retrieved_position_ids,
                original_vis_feats=original_vis_feats,
            )
            return {"loss": gen["loss"], "retrieval_loss": None, "generation_loss": gen["loss"], "logits": gen["logits"]}

        if texts is None:
            raise ValueError("retrieval and joint modes require texts")

        img_norm, img_raw, img_mask, img_pos, img_orig = self.encode_images(
            images=images,
            pre_extracted_feats=pre_extracted_feats,
            return_raw_feats=True,
            return_mask=True,
            return_position_ids=True,
            return_orig_feats=True,
        )
        txt_norm, _, txt_mask = self.encode_texts(texts, return_raw_feats=True)
        retrieval_loss = self.colbert_loss(
            query_embeddings=txt_norm,
            doc_embeddings=img_norm,
            query_attention_mask=txt_mask,
            doc_attention_mask=img_mask,
            hard_negative_k=hard_negative_k,
            hard_negative_ratio=hard_negative_ratio,
            batch_image_ids=batch_image_ids,
        )

        if mode == "retrieval":
            return {
                "loss": retrieval_loss,
                "retrieval_loss": retrieval_loss,
                "generation_loss": None,
                "image_features": img_norm,
                "text_features": txt_norm,
            }
        if mode != "joint":
            raise ValueError("mode must be retrieval, generation, or joint")

        scores, patch_scores = colbert_maxsim(txt_norm, txt_mask, img_norm, img_mask)
        selected = self.topk_selector(
            scores=scores,
            doc_features=img_raw,
            doc_mask=img_mask,
            top_k=top_k or self.top_k,
            position_ids=img_pos,
            original_features=img_orig,
            temperature=topk_temperature,
        )
        ret_feats, ret_masks, topk_idx, ret_pos, selected_orig = selected

        generation_loss = None
        logits = None
        if labels is not None and generation_texts is not None:
            gen = self._generation_step_from_retrieval(
                ret_feats,
                ret_masks,
                generation_texts,
                labels=labels,
                system_prompt=system_prompt,
                retrieved_position_ids=ret_pos,
                original_vis_feats=selected_orig,
            )
            generation_loss = gen["loss"]
            logits = gen["logits"]

        loss = self.lambda_retrieval * retrieval_loss
        if generation_loss is not None:
            loss = loss + self.lambda_generation * generation_loss

        return {
            "loss": loss,
            "retrieval_loss": retrieval_loss,
            "generation_loss": generation_loss,
            "logits": logits,
            "topk_idx": topk_idx,
            "patch_scores": patch_scores,
        }

    def save_pretrained(self, save_dir: str) -> None:
        os.makedirs(save_dir, exist_ok=True)
        if hasattr(self.text_encoder, "peft_config"):
            if self.enable_retrieval_lora and "retrieval" in self.text_encoder.peft_config:
                self.text_encoder.save_pretrained(
                    os.path.join(save_dir, "lora_retrieval"),
                    selected_adapters=["retrieval"],
                )
            if self.enable_generation_lora and "generation" in self.text_encoder.peft_config:
                self.text_encoder.save_pretrained(
                    os.path.join(save_dir, "lora_generation"),
                    selected_adapters=["generation"],
                )
        torch.save(self.fusion.state_dict(), os.path.join(save_dir, "gated_fusion.pt"))
        logging.info("Saved trainable E2E-VisRAG weights to %s", save_dir)
