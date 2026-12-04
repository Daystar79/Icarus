#!/usr/bin/env python3
"""
merge_and_export.py — Merge LoRA Adapter & Export to GGUF
=========================================================
Bakes trained LoRA weights back into Ministral 3 3B base model,
saves merged safetensors, converts to FP16 GGUF, and quantizes to Q4_K_M.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
from peft import PeftModel

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

def run_cmd(cmd, cwd=None):
    print(f"[*] Running: {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    res = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, check=True)
    return res

def load_base_model_cpu(model_path: str):
    """Loads CausalLM (Qwen3, Llama, etc.) or VLM text-backbone (Ministral 3) on CPU for clean merging."""
    cfg = AutoConfig.from_pretrained(model_path)
    archs = " ".join(getattr(cfg, "architectures", None) or []).lower()
    is_vlm = any(tok in archs for tok in ("conditionalgeneration", "imagetext", "mistral3"))
    loader = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    print(f"  Model loader: {loader.__name__} (architectures={getattr(cfg, 'architectures', None)})")
    return loader.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cpu",  # Use system RAM (32GB) for clean weight merging
    )


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA and Export Icarus SLM (Qwen3-4B / Ministral-3-3B) to GGUF")
    parser.add_argument("--base-model", type=str, default="huihui-ai/Huihui-Qwen3-4B-Instruct-2507-abliterated",
                        help="Path or Hugging Face ID of base model")
    parser.add_argument("--adapter-dir", type=Path, default=Path("checkpoints/qwen3-4b-icarus-lora"),
                        help="Path to trained LoRA adapter directory")
    parser.add_argument("--merged-dir", type=Path, default=Path("merged_model/Qwen3-4B-Icarus"),
                        help="Path where merged Hugging Face safetensors should be saved")
    parser.add_argument("--output-gguf-f16", type=Path, default=Path("icarus-qwen3-4b-f16.gguf"),
                        help="Path for unquantized GGUF output")
    parser.add_argument("--output-gguf-q4", type=Path, default=Path("icarus-qwen3-4b-q4_k_m.gguf"),
                        help="Path for quantized Q4_K_M GGUF output")
    parser.add_argument("--quant-type", type=str, default="Q4_K_M", help="Quantization type (Q4_K_M, Q8_0, etc.)")
    parser.add_argument("--llama-cpp-dir", type=Path,
                        default=Path(os.environ.get("LLAMA_CPP_DIR", "../CustomModel/llama.cpp")),
                        help="Path to llama.cpp checkout (defaults to $LLAMA_CPP_DIR or ../CustomModel/llama.cpp)")
    parser.add_argument("--skip-quantize", action="store_true", help="Skip quantization step")
    args = parser.parse_args()

    print("=" * 70)
    print("MINISTRAL 3 3B — LORA MERGE & GGUF EXPORT PIPELINE")
    print("=" * 70)
    print(f"Base Model:    {args.base_model}")
    print(f"LoRA Adapter:  {args.adapter_dir}")
    print(f"Merged Target: {args.merged_dir}")
    print(f"Target GGUF:   {args.output_gguf_q4}")
    print("=" * 70)

    if not args.adapter_dir.exists():
        print(f"[ERROR] Adapter directory does not exist: {args.adapter_dir}")
        print("Train the model first using train_lora.py!")
        sys.exit(1)

    # 1. Load Base Model and Adapter
    print("\n[1/4] Loading base model and attaching LoRA adapter...")
    base_model = load_base_model_cpu(args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_dir)

    print("  Merging adapter weights into base model...")
    lora_model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    merged_model = lora_model.merge_and_unload()

    # 2. Save Merged HF Model
    print(f"\n[2/4] Saving merged Safetensors weights to: {args.merged_dir}...")
    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(args.merged_dir)
    tokenizer.save_pretrained(args.merged_dir)
    print("  Merged Safetensors checkpoint saved successfully.")

    # 3. Convert to GGUF using llama.cpp
    print(f"\n[3/4] Converting to GGUF format ({args.output_gguf_f16})...")
    convert_script = args.llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        print(f"[ERROR] convert_hf_to_gguf.py not found at {convert_script}")
        sys.exit(1)

    python_bin = sys.executable
    convert_cmd = [
        python_bin,
        str(convert_script),
        str(args.merged_dir),
        "--outfile", str(args.output_gguf_f16),
        "--outtype", "f16"
    ]
    run_cmd(convert_cmd)
    print(f"  FP16 GGUF generated at: {args.output_gguf_f16}")

    # 4. Quantize to Q4_K_M
    if not args.skip_quantize:
        quant_bin = args.llama_cpp_dir / "build/bin/llama-quantize"
        if not quant_bin.exists():
            print(f"[WARN] Quantize binary not found at {quant_bin}. Compiling engine...")
            run_cmd(["cmake", "--build", str(args.llama_cpp_dir / "build"), "--target", "llama-quantize", "-j4"])

        print(f"\n[4/4] Quantizing GGUF to {args.quant_type} ({args.output_gguf_q4})...")
        quant_cmd = [
            str(quant_bin),
            str(args.output_gguf_f16),
            str(args.output_gguf_q4),
            args.quant_type
        ]
        run_cmd(quant_cmd)
        print(f"\n[SUCCESS] Final Quantized GGUF ready: {args.output_gguf_q4}")
        print(f"Size: {args.output_gguf_q4.stat().st_size / (1024*1024):.1f} MB")
        print("\nReady for LM Studio, Simulacra, or llama-cli!")

    # 5. Post-export smoke validation: GGUF magic, non-zero size, and the chat
    # template embedded in metadata (must match training/chat_template.jinja).
    print("\n[5/5] Post-export smoke validation...")
    gguf_outputs = [args.output_gguf_f16]
    if not args.skip_quantize:
        gguf_outputs.append(args.output_gguf_q4)
    for gguf_path in gguf_outputs:
        if not gguf_path.exists() or gguf_path.stat().st_size == 0:
            print(f"[ERROR] GGUF missing or empty: {gguf_path}")
            sys.exit(1)
        with open(gguf_path, "rb") as fh:
            magic = fh.read(4)
        if magic != b"GGUF":
            print(f"[ERROR] {gguf_path} is not a valid GGUF file (magic={magic!r})")
            sys.exit(1)
        print(f"  OK: {gguf_path} ({gguf_path.stat().st_size / (1024*1024):.1f} MB, GGUF magic valid)")

    sys.path.insert(0, str(args.llama_cpp_dir))
    try:
        from gguf import GGUFReader
        gguf_path = args.output_gguf_q4 if not args.skip_quantize else args.output_gguf_f16
        reader = GGUFReader(str(gguf_path))
        embedded = None
        for f in reader.fields.values():
            if f.name == "tokenizer.chat_template":
                embedded = bytes(f.parts[f.data[0]]).decode("utf-8", errors="replace")
        expected = getattr(tokenizer, "chat_template", None)
        if embedded is not None and expected and embedded.strip() != expected.strip():
            print("[WARN] Embedded chat template differs from adapter tokenizer.chat_template")
        elif embedded is not None:
            print("  OK: GGUF metadata embeds tokenizer.chat_template verbatim")
        else:
            print("[WARN] No tokenizer.chat_template found in GGUF metadata")
    except Exception as e:
        print(f"[WARN] Could not inspect GGUF metadata: {e}")

if __name__ == "__main__":
    main()
