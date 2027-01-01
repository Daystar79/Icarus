"""Fast <=2-epoch LoRA SFT for Ministral-3-3B-Base-2512 on RX 6800 XT (16 GB VRAM).

Key properties:
- Defaults to native FP16 (torch.float16) for RDNA 2 / RX 6800 XT (gfx1030), which has
  hardware FP16 acceleration (unlike BF16, which is slower on RDNA 2).
- Uses plain FP16 LoRA (no slow 4-bit QLoRA dequantization overhead — 3B fits in 16 GB).
- Freezes vision tower & multimodal projector so training stays fast and vision stays intact.
- Applies LoRA strictly to language attention + MLP layers.
- Masks loss to assistant tokens only (-100 on BOS, system, and user tokens).
- Truncates overlong sequences middle-out (preserving system contract + recent context + target).
- Evaluates after each epoch and keeps the lowest-eval-loss checkpoint (caps at 2 epochs).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = REPO_ROOT.parent / "CustomModel" / "base_model" / "Ministral-3-3B-Base"
DEFAULT_CHAT_TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
FROZEN_NAME_HINTS = ("vision", "multi_modal_projector", "mm_projector", "image_newline")


def format_and_tokenize(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int = 2048,
    head_keep: int = 512,
) -> dict[str, list[int]]:
    """Render Mistral 3 chat format with assistant-only loss masking.

    Overlong prompts are truncated middle-out while keeping the entire final
    assistant target intact whenever it fits within ``max_seq_len``.
    """
    input_ids: list[int] = []
    labels: list[int] = []

    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    if bos_id is not None:
        input_ids.append(bos_id)
        labels.append(-100)

    def _encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            toks = _encode(f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]")
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "user":
            toks = _encode(f"[INST]{content}[/INST]")
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "assistant":
            toks = _encode(content)
            if eos_id is not None:
                toks.append(eos_id)
            input_ids.extend(toks)
            labels.extend(toks)
        else:
            raise ValueError(f"Unsupported role: {role!r}")

    if len(input_ids) > max_seq_len:
        # Middle-out truncation: keep head_keep tokens (system/contract) and tail tokens (recent + target).
        keep_head = min(head_keep, max_seq_len // 3)
        keep_tail = max_seq_len - keep_head
        input_ids = input_ids[:keep_head] + input_ids[-keep_tail:]
        labels = labels[:keep_head] + labels[-keep_tail:]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def load_jsonl_messages(path: Path) -> list[list[dict[str, str]]]:
    rows: list[list[dict[str, str]]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            msgs = item.get("messages")
            if isinstance(msgs, list) and msgs:
                rows.append(msgs)
    return rows


def freeze_vision_modules(model: Any) -> int:
    """Freeze vision encoder & projector parameters. Returns count of frozen params."""
    frozen = 0
    for name, param in model.named_parameters():
        low = name.lower()
        if any(hint in low for hint in FROZEN_NAME_HINTS):
            param.requires_grad = False
            frozen += param.numel()
    return frozen


def _register_triton_attention() -> str:
    """Register RDNA2 causal GQA Triton FlashAttention-2 into transformers.

    Named ``"triton_gqa"`` (without ``"flash"``) so transformers 5.x does not
    attempt to lazy-import hub flash-attn kernels during model construction.
    Returns ``"triton_gqa"`` if Triton is available, otherwise ``"sdpa"``.
    """
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    try:
        from triton_attn import HAS_TRITON, triton_flash_attn
    except Exception:
        return "sdpa"

    if not HAS_TRITON:
        return "sdpa"

    sdpa_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa")

    def triton_gqa_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if (
            attention_mask is None
            and query.is_cuda
            and query.shape[2] == key.shape[2]
            and query.shape[-1] in (32, 64, 128)
            and query.dtype in (torch.float16, torch.bfloat16)
        ):
            out = triton_flash_attn(query, key, value, scaling=scaling)
            return out.transpose(1, 2).contiguous(), None
        if sdpa_fn is not None:
            return sdpa_fn(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        raise RuntimeError("No SDPA fallback available for masked/unsupported attention shape.")

    ALL_ATTENTION_FUNCTIONS["triton_gqa"] = triton_gqa_forward
    return "triton_gqa"


def load_base_model(model_path: str, dtype: Any, attn_implementation: str = "triton_flash"):
    """Load Ministral-3-3B-Base-2512 as a multimodal image-text-to-text model."""
    from transformers import AutoModelForCausalLM

    target_attn = attn_implementation
    if attn_implementation in ("triton_flash", "triton_gqa"):
        target_attn = _register_triton_attention()

    kwargs = {"dtype": dtype, "device_map": "auto", "attn_implementation": "sdpa", "local_files_only": True, "use_kernels": False}
    from transformers import AutoModelForImageTextToText  # type: ignore

    model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)

    if target_attn == "triton_gqa":
        # Set attention backend after construction so transformers 5.x accepts the custom registry key.
        model.config._attn_implementation = "triton_gqa"
        if hasattr(model.config, "text_config") and model.config.text_config is not None:
            model.config.text_config._attn_implementation = "triton_gqa"
        for mod in model.modules():
            if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
                mod.config._attn_implementation = "triton_gqa"
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train <=2-epoch LoRA on Ministral-3-3B-Base-2512.")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "ministral-3b-icarus-lora")
    parser.add_argument("--chat-template", type=Path, default=DEFAULT_CHAT_TEMPLATE)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16", help="fp16 is native/fastest on RX 6800 XT (gfx1030)")
    parser.add_argument("--attn", default="triton_flash", help="triton_flash uses custom RDNA2 Triton GQA FlashAttention-2 (falls back to sdpa if unavailable)")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=15, help="Save & eval checkpoint every N optimizer steps for safe pause/resume")
    parser.add_argument("--resume", action="store_true", help="Auto-resume from the latest checkpoint-* in --output-dir")
    args = parser.parse_args()

    if args.epochs > 2:
        raise SystemExit(f"Refusing --epochs={args.epochs}: Icarus caps base runs at <= 2 epochs to prevent overfitting.")

    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), fix_mistral_regex=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.chat_template.is_file():
        tokenizer.chat_template = args.chat_template.read_text(encoding="utf-8")

    train_msgs = load_jsonl_messages(args.train_file)
    val_msgs = load_jsonl_messages(args.val_file)
    if not train_msgs or not val_msgs:
        raise SystemExit("Train or val dataset is empty.")

    train_ds = Dataset.from_list([format_and_tokenize(m, tokenizer, args.max_seq_len) for m in train_msgs])
    val_ds = Dataset.from_list([format_and_tokenize(m, tokenizer, args.max_seq_len) for m in val_msgs])
    print(f"Loaded {len(train_ds)} train / {len(val_ds)} val examples (max_seq_len={args.max_seq_len})")

    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    model = load_base_model(str(args.base_model), dtype=torch_dtype, attn_implementation=args.attn)
    model.config.use_cache = False
    frozen_params = freeze_vision_modules(model)
    print(f"Loaded in {args.dtype} (attn={args.attn}); frozen vision/projector parameters: {frozen_params:,}")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        fp16=(args.dtype == "fp16"),
        bf16=(args.dtype == "bf16"),
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        dataloader_num_workers=4,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=3,
        report_to="none",
        seed=args.seed,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    resume_ckpt: str | None = None
    if args.resume:
        ckpts = sorted(
            args.output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_ckpt = str(ckpts[-1])
            print(f"Resuming from checkpoint: {resume_ckpt}")
        else:
            print("No checkpoint-* found; starting from scratch.")

    trainer.train(resume_from_checkpoint=resume_ckpt)
    best_dir = args.output_dir / "best_adapter"
    trainer.model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    print(f"Saved best adapter to {best_dir}")


if __name__ == "__main__":
    main()
