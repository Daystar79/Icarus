#!/usr/bin/env python3
"""
train_lora.py — LoRA Supervised Fine-Tuning for Ministral 3 3B
=============================================================
Fine-tunes Ministral-3-3B-Base on mixed Cognitive Middle Layer + General Chat
dataset using PEFT LoRA on AMD Radeon RX 6800 XT (ROCm 6.2 / Navi 21 gfx1030).
"""

import argparse
import os
import sys
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

# AMD ROCm Navi 21 target environment override
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

MISTRAL3_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}"
    "[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]"
    "{% elif message['role'] == 'user' %}"
    "[INST]{{ message['content'] }}[/INST]"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] }}{{ eos_token }}"
    "{% endif %}"
    "{% endfor %}"
)

def format_and_tokenize(sample, tokenizer, max_seq_length=2048):
    """
    Applies Mistral chat template and masks all non-assistant tokens (-100) so
    loss is computed strictly on assistant turns, supporting both single-turn
    (`sim_decide`) and multi-turn (`sim_render_chat`, Stage 0) conversations.
    """
    messages = sample["messages"]
    input_ids = []
    labels = []

    if tokenizer.bos_token_id is not None:
        input_ids.append(tokenizer.bos_token_id)
        labels.append(-100)

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            seg = f"[SYSTEM_PROMPT]{content}[/SYSTEM_PROMPT]"
            ids = tokenizer.encode(seg, add_special_tokens=False)
            input_ids.extend(ids)
            labels.extend([-100] * len(ids))
        elif role == "user":
            seg = f"[INST]{content}[/INST]"
            ids = tokenizer.encode(seg, add_special_tokens=False)
            input_ids.extend(ids)
            labels.extend([-100] * len(ids))
        elif role == "assistant":
            ids = tokenizer.encode(content, add_special_tokens=False)
            if tokenizer.eos_token_id is not None:
                ids.append(tokenizer.eos_token_id)
            input_ids.extend(ids)
            labels.extend(ids)

    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

def main():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for Ministral 3 3B on ROCm")
    parser.add_argument("--model-path", type=str, default="mistralai/Ministral-3-3B-Base-2512",
                        help="Hugging Face repo id or local path to Ministral base model")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"),
                        help="Directory containing train.jsonl and val.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/ministral-3b-cognitive-lora",
                        help="Output directory for LoRA adapters")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Per device train batch size")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--dry-run", action="store_true", help="Perform setup and validation check without running training")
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
    print(f"Precision:        bfloat16")
    print(f"LoRA Target:      q, k, v, o, gate, up, down (r={args.lora_r}, alpha={args.lora_alpha})")
    print(f"Effective Batch:  {args.batch_size * args.grad_accum}")
    print("=" * 70)

    # 1. Tokenizer Setup
    print("[1/5] Loading Tokenizer & setting Chat Template...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        tokenizer.chat_template = MISTRAL3_CHAT_TEMPLATE
        print("  Attached Mistral 3 Chat Template to base tokenizer.")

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
        print("\n[DRY RUN] Dataset tokenized and verified successfully! Exiting dry run.")
        return

    # 3. Model Loading
    print(f"[3/5] Loading Base Model ({args.model_path}) in bfloat16...")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    model.gradient_checkpointing_enable()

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
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch" if val_path.exists() else "no",
        save_strategy="epoch",
        save_total_limit=2,
        dataloader_num_workers=2,
        report_to=["tensorboard"],
        logging_dir=f"{args.output_dir}/logs",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset.get("validation", None),
        data_collator=data_collator,
    )

    print("\n>>> Launching LoRA Training on AMD Radeon RX 6800 XT <<<")
    trainer.train()

    print("\n[SUCCESS] Training complete! Saving final LoRA adapter...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"LoRA weights saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
