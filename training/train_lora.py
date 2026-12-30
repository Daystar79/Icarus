#!/usr/bin/env python3
"""
train_lora.py — LoRA Supervised Fine-Tuning for Ministral 3 3B
=============================================================
Fine-tunes Ministral-3-3B-Base on mixed Cognitive Middle Layer + General Chat
dataset using PEFT LoRA on AMD Radeon RX 6800 XT (ROCm 6.2 / Navi 21 gfx1030).
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path
import math
import torch
from torch.utils.checkpoint import checkpoint
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

# AMD ROCm Navi 21 target environment override
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
# Avoid allocator fragmentation on the 16 GB RX 6800 XT during long-sequence training
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from triton_attn import HAS_TRITON, triton_flash_attn  # noqa: E402

DEFAULT_CHAT_TEMPLATE = SCRIPT_DIR / "chat_template.jinja"

FORBIDDEN_CONTENT_TOKENS = (
    "<think>", "</think>", "[INST]", "[/INST]",
    "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "<s>", "</s>",
)

def load_chat_template(path: Path) -> str:
    """
    Loads the canonical Mistral 3 chat template from chat_template.jinja so the
    training-time formatting can never drift from the stored template file
    (which is also the template embedded into the exported GGUF metadata).
    """
    if not path.exists():
        print(f"[ERROR] Chat template not found at: {path}")
        sys.exit(1)
    return path.read_text(encoding="utf-8")

def truncate_middle_out(input_ids, labels, max_seq_length, head=512):
    """
    Truncates over-long samples middle-out: keeps a `head`-token prefix (the
    system prompt plus the start of the first user turn, which carries the
    output contract) and the tail (recent Golem context plus the assistant
    reply, which is the loss target). Both sequences are sliced identically so
    the loss mask stays aligned.
    """
    if len(input_ids) <= max_seq_length:
        return input_ids, labels
    head = min(head, max_seq_length // 2)
    return input_ids[:head] + input_ids[-(max_seq_length - head):], \
           labels[:head] + labels[-(max_seq_length - head):]

def load_base_model(model_path: str, dtype: torch.dtype = torch.float16):
    """Loads CausalLM models (Qwen3, Llama, etc.) or VLM text-backbones (Ministral 3)."""
    cfg = AutoConfig.from_pretrained(model_path)
    archs = " ".join(getattr(cfg, "architectures", None) or []).lower()
    is_vlm = any(tok in archs for tok in ("conditionalgeneration", "imagetext", "mistral3"))
    loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    print(f"  Model loader: {loader.__name__} (architectures={getattr(cfg, 'architectures', None)})")
    return loader.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="auto",
    )


def format_and_tokenize(sample, tokenizer, max_seq_length=2048):
    """
    Applies the exact chat template stored in chat_template.jinja via
    tokenizer.apply_chat_template, then masks all non-assistant tokens (-100)
    so loss is computed strictly on assistant turns, supporting both
    single-turn (`sim_decide`) and multi-turn (`sim_render_chat`, Stage 0)
    conversations.

    The template emits each message as a concatenated segment (whitespace
    trimmed), so the token span of message i is
    [len(prefix(messages[:i])), len(prefix(messages[:i+1]))). Assistant spans
    are unmasked; everything else (bos, system, user) is -100.
    """
    messages = sample["messages"]
    # Render with the jinja template, then tokenize the rendered text (the
    # template's output is pure concatenation of per-message segments, so the
    # tokenization of each message prefix is an exact prefix of the full one).
    input_ids = tokenizer(
        tokenizer.apply_chat_template(messages, tokenize=False),
        add_special_tokens=False,
    )["input_ids"]
    labels = [-100] * len(input_ids)

    prefix_lens = [0]
    for i in range(1, len(messages) + 1):
        prefix_text = tokenizer.apply_chat_template(messages[:i], tokenize=False)
        prefix_lens.append(len(tokenizer(prefix_text, add_special_tokens=False)["input_ids"]))

    for i, msg in enumerate(messages):
        if msg["role"] == "assistant":
            for t in range(prefix_lens[i], min(prefix_lens[i + 1], len(input_ids))):
                labels[t] = input_ids[t]

    input_ids, labels = truncate_middle_out(input_ids, labels, max_seq_length)

    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

def verify_tokenization(raw_dataset, tokenized_dataset, tokenizer, n_show=3):
    """
    Dry-run quality gate: confirms assistant tokens are unmasked, system/user
    tokens are -100, the mask aligns exactly with the jinja template output,
    and assistant content never contains forbidden control tokens.
    """
    total_unmasked = 0
    for split in tokenized_dataset:
        for i, sample in enumerate(tokenized_dataset[split]):
            ids, labels = sample["input_ids"], sample["labels"]
            assert len(ids) == len(labels), f"{split}[{i}]: input/label length mismatch"
            unmasked = [t for t, l in zip(ids, labels) if l != -100]
            assert all(l == t for t, l in zip(ids, labels) if l != -100), \
                f"{split}[{i}]: label != input_id on unmasked position"
            total_unmasked += len(unmasked)
            assert len(unmasked) > 0, f"{split}[{i}]: no unmasked assistant tokens"

            # Mask must align with the template: unmasked span boundaries must
            # equal the assistant-turn prefix boundaries of the jinja rendering.
            raw = raw_dataset[split][i]["messages"]
            prefix_lens = [0]
            for k in range(1, len(raw) + 1):
                prefix_text = tokenizer.apply_chat_template(raw[:k], tokenize=False)
                prefix_lens.append(len(tokenizer(prefix_text, add_special_tokens=False)["input_ids"]))
            # Recompute expected on the full (untruncated) token ids, then apply
            # the same left-truncation as format_and_tokenize.
            full_ids = tokenizer(
                tokenizer.apply_chat_template(raw, tokenize=False),
                add_special_tokens=False,
            )["input_ids"]
            expected = [-100] * len(full_ids)
            for k, msg in enumerate(raw):
                if msg["role"] == "assistant":
                    for t in range(prefix_lens[k], min(prefix_lens[k + 1], len(full_ids))):
                        expected[t] = full_ids[t]
            _, expected = truncate_middle_out(full_ids, expected, len(ids))
            assert labels == expected, f"{split}[{i}]: label mask diverges from chat_template.jinja"

            # Quality gate: no forbidden control tokens inside assistant content.
            assistant_text = "".join(m["content"] for m in raw if m["role"] == "assistant")
            for tok in FORBIDDEN_CONTENT_TOKENS:
                assert tok not in assistant_text, f"{split}[{i}]: forbidden token {tok!r} in assistant content"

            if split == "train" and i < n_show:
                text = tokenizer.decode(unmasked)
                print(f"  [{split} sample {i}] {len(ids)} tokens total, {len(unmasked)} unmasked "
                      f"(assistant-only). Decoded head: {text[:100]!r}")
    print(f"  Mask verification passed for all samples; {total_unmasked} assistant tokens unmasked in total.")

def _chunked_sdpa_block(q_c, k_c, v_c, mask_c, scale, start, end):
    """Exact causal SDPA for a single query chunk using native GQA (no eager K/V expand)."""
    if mask_c is not None:
        return torch.nn.functional.scaled_dot_product_attention(
            q_c, k_c, v_c, attn_mask=mask_c, scale=scale, enable_gqa=True
        )
    if start == 0:
        return torch.nn.functional.scaled_dot_product_attention(
            q_c, k_c, v_c, is_causal=True, scale=scale, enable_gqa=True
        )
    q_idx = torch.arange(start, end, device=q_c.device).unsqueeze(1)
    k_idx = torch.arange(0, end, device=q_c.device).unsqueeze(0)
    return torch.nn.functional.scaled_dot_product_attention(
        q_c, k_c, v_c, attn_mask=(k_idx <= q_idx), scale=scale, enable_gqa=True
    )


def chunked_sdpa_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Fast, memory-bounded exact causal SDPA for long sequences on 16 GB ROCm GPUs.

    Uses chunk=1024 native SDPA with enable_gqa=True (~2.1x faster than eager
    512-token math attention). Only enables per-chunk gradient checkpointing for
    very long sequences (q_len > 5600) to avoid double-checkpointing overhead on
    typical ~4.5k-token samples while keeping worst-case ~7.1k samples under 16 GiB.
    """
    _b, _h, q_len, d = query.shape
    scale = (1.0 / math.sqrt(d)) if scaling is None else scaling
    chunk = 1024
    outs = []
    use_ckpt = module.training and query.requires_grad and q_len > 5600
    for start in range(0, q_len, chunk):
        end = min(start + chunk, q_len)
        q_c = query[:, :, start:end, :]
        k_c = key[:, :, :end, :]
        v_c = value[:, :, :end, :]
        mask_c = attention_mask[:, :, start:end, :end] if attention_mask is not None else None
        if use_ckpt:
            outs.append(checkpoint(_chunked_sdpa_block, q_c, k_c, v_c, mask_c, scale, start, end, use_reentrant=False))
        else:
            outs.append(_chunked_sdpa_block(q_c, k_c, v_c, mask_c, scale, start, end))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


def triton_flash_attn_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Causal GQA FlashAttention-2 in Triton for RDNA2 (gfx1030) and general CUDA/ROCm GPUs.

    Falls back to chunked_sdpa_forward if a non-null padding mask or unsupported
    head_dim/device/dtype is encountered.
    """
    if (
        HAS_TRITON
        and attention_mask is None
        and query.is_cuda
        and query.shape[2] == key.shape[2]
        and query.shape[-1] in (32, 64, 128)
        and query.dtype in (torch.float16, torch.bfloat16)
    ):
        out = triton_flash_attn(query, key, value, scaling=scaling)
        return out.transpose(1, 2).contiguous(), None
    return chunked_sdpa_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)


ALL_ATTENTION_FUNCTIONS["chunked_sdpa"] = chunked_sdpa_forward
ALL_ATTENTION_FUNCTIONS["triton_flash"] = triton_flash_attn_forward


class MaskedLMHeadTrainer(Trainer):
    """Computes LM-head logits & cross-entropy ONLY on unmasked assistant tokens.

    Mathematically identical to standard causal-LM cross-entropy, while cutting
    Qwen3's 152K-vocab logits VRAM from ~2-4 GiB per step down to ~40 MiB at
    8K context so full MAX_SEQ_LEN=8192 fits on the 16 GB RX 6800 XT.
    """

    loss_is_scaled_for_ga = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_is_scaled_for_ga = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if not (hasattr(base, "model") and hasattr(base, "lm_head")):
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        fwd_kwargs = {k: v for k, v in inputs.items() if k != "labels"}
        outputs = base.model(**fwd_kwargs, use_cache=False)
        hidden_states = outputs.last_hidden_state

        shift_hidden = hidden_states[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels.ne(-100)

        if mask.any():
            masked_hidden = shift_hidden[mask]
            masked_labels = shift_labels[mask]
            logits = base.lm_head(masked_hidden).float()
            loss = torch.nn.functional.cross_entropy(logits, masked_labels, reduction="mean")
        else:
            loss = hidden_states.sum() * 0.0

        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for Icarus SLMs (Qwen3-4B / Ministral-3-3B) on ROCm")
    parser.add_argument("--model-path", type=str, default="huihui-ai/Huihui-Qwen3-4B-Instruct-2507-abliterated",
                        help="Hugging Face repo id or local path to base model")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"),
                        help="Directory containing train.jsonl and val.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/qwen3-4b-icarus-lora",
                        help="Output directory for LoRA adapters")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    # Batch 1 x grad-accum 16 keeps the effective batch at 16 while halving the
    # SDPA/activation footprint: seq up to 6144 at batch 2 OOMs the 16 GB VRAM.
    parser.add_argument("--batch-size", type=int, default=1, help="Per device train batch size")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    # 2048 fits the 16 GB RX 6800 XT with batch 1 + gradient checkpointing on the
    # ROCm math-SDPA fallback. With compact decision_context packets, 2048-3072 covers
    # typical turns; over-long samples are middle-out truncated.
    parser.add_argument("--max-seq-len", type=int, default=2048,
                        help="Maximum sequence length (2048 fits 16 GB VRAM safely)")
    parser.add_argument("--chat-template", type=Path, default=None,
                        help="Optional custom chat template .jinja (defaults to model's native template; pass training/chat_template.jinja for Ministral-3-3B-Base)")
    parser.add_argument("--dry-run", action="store_true", help="Perform setup and validation check without running training")
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16",
                        help="Training precision (fp16 is ~3x faster than bf16 on RX 6800 XT / gfx1030)")
    parser.add_argument("--attn-backend", choices=("auto", "triton_flash", "chunked_sdpa", "sdpa"), default="auto",
                        help="Attention implementation (auto uses triton_flash when Triton is available)")
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Optional max optimizer steps (-1 = full epochs)")
    parser.add_argument("--save-steps", type=int, default=0,
                        help="Save a resumable checkpoint every N optimizer steps (0 = save once per epoch)")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                        help="Checkpoint directory to resume training from")
    args = parser.parse_args()

    train_path = args.data_dir / "train.jsonl"
    val_path = args.data_dir / "val.jsonl"

    if not train_path.exists():
        print(f"[ERROR] Train split not found at: {train_path}")
        print("Please run prepare_dataset.py first!")
        sys.exit(1)

    print("=" * 70)
    print("MINISTRAL 3 3B — COGNITIVE MIDDLE LAYER LORA TRAINING")
    print("=" * 70)
    print(f"Base Model:       {args.model_path}")
    print(f"Train Dataset:    {train_path}")
    print(f"Val Dataset:      {val_path if val_path.exists() else 'None'}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Precision:        {args.precision}")
    print(f"Attention:        {args.attn_backend} (triton={HAS_TRITON})")
    print(f"LoRA Target:      q, k, v, o, gate, up, down (r={args.lora_r}, alpha={args.lora_alpha})")
    print(f"Effective Batch:  {args.batch_size * args.grad_accum}")
    print("=" * 70)

    # 1. Tokenizer Setup — preserve native chat template (e.g. Qwen3 ChatML) unless
    # --chat-template is explicitly provided (or the model has no native template).
    print("[1/5] Loading Tokenizer...")
    tok_kwargs = {"fix_mistral_regex": True} if "mistral" in args.model_path.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.chat_template is not None:
        tokenizer.chat_template = load_chat_template(args.chat_template)
        print(f"  Chat template loaded from: {args.chat_template}")
    elif not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = load_chat_template(DEFAULT_CHAT_TEMPLATE)
        print(f"  No native chat_template found; fell back to: {DEFAULT_CHAT_TEMPLATE}")
    else:
        print("  Using model's native chat_template.")

    # 2. Dataset Loading & Mapping
    print("[2/5] Tokenizing dataset with response-only loss masking...")
    dataset_dict = {"train": str(train_path)}
    if val_path.exists():
        dataset_dict["validation"] = str(val_path)
        
    raw_dataset = load_dataset("json", data_files=dataset_dict)
    tokenized_dataset = raw_dataset.map(
        lambda s: format_and_tokenize(s, tokenizer, max_seq_length=args.max_seq_len),
        remove_columns=raw_dataset["train"].column_names,
        desc="Tokenizing samples"
    )

    print(f"  Train samples: {len(tokenized_dataset['train'])}")
    if "validation" in tokenized_dataset:
        print(f"  Validation samples: {len(tokenized_dataset['validation'])}")

    if args.dry_run:
        print("\n[DRY RUN] Verifying assistant-only loss masking against chat_template.jinja...")
        verify_tokenization(raw_dataset, tokenized_dataset, tokenizer)
        print("\n[DRY RUN] Dataset tokenized and verified successfully! Exiting dry run.")
        return

    # 3. Model Loading
    model_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    print(f"[3/5] Loading Base Model ({args.model_path}) in {args.precision}...")
    model = load_base_model(args.model_path, dtype=model_dtype)
    attn_impl = args.attn_backend
    if attn_impl == "auto":
        attn_impl = "triton_flash" if HAS_TRITON else ("chunked_sdpa" if args.max_seq_len > 4096 else "sdpa")
    if attn_impl != "sdpa":
        print(f"  Using {attn_impl} attention for max_seq_len={args.max_seq_len} (fits 16 GB ROCm VRAM).")
        model.config._attn_implementation = attn_impl
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 4. LoRA Setup
    print("[4/5] Injecting LoRA adapters into text projections...")
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Training
    print("[5/5] Initializing Trainer...")
    # transformers v5 removed warmup_ratio/logging_dir: express the 5% warmup
    # as an absolute step count derived from the dataset size.
    steps_per_epoch = -(-len(tokenized_dataset["train"]) // (args.batch_size * args.grad_accum))
    warmup_steps = max(1, int(0.05 * steps_per_epoch * args.epochs))
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        # Eval batch must match train batch: long Golem payloads at eval batch 8
        # materialize huge SDPA buffers and OOM the 16 GB RX 6800 XT.
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        max_steps=args.max_steps,
        fp16=(args.precision == "fp16"),
        bf16=(args.precision == "bf16"),
        optim="adafactor",
        logging_steps=10,
        eval_strategy="epoch" if val_path.exists() else "no",
        save_strategy="steps" if args.save_steps > 0 else "epoch",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=2,
        # ROCm/HIP cannot share CUDA tensors with dataloader workers (the
        # collator holds the model), so keep workers at 0.
        dataloader_num_workers=0,
        report_to=["tensorboard"] if importlib.util.find_spec("tensorboard") is not None else [],
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    trainer = MaskedLMHeadTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset.get("validation", None),
        data_collator=data_collator,
    )

    print("\n>>> Launching LoRA Training on AMD Radeon RX 6800 XT <<<")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print("\n[SUCCESS] Training complete! Saving final LoRA adapter...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA weights saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
