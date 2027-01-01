"""Merge a trained LoRA adapter into Ministral-3-3B-Base-2512 and export GGUF.

Produces:
- Merged bfloat16 Hugging Face directory (``merged_model/``)
- Quantized text GGUF (``Q4_K_M``, ~2.0 GB) via ``llama-quantize``
- Optional ``mmproj`` F16 GGUF if ``convert_hf_to_gguf.py`` is available in ``LLAMA_CPP_DIR``
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = REPO_ROOT.parent / "CustomModel" / "base_model" / "Ministral-3-3B-Base"


def _find_converter(llama_cpp_dir: Path | None) -> Path | None:
    candidates: list[Path] = []
    if llama_cpp_dir is not None:
        candidates.append(llama_cpp_dir / "convert_hf_to_gguf.py")
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "convert_hf_to_gguf.py")
    candidates.extend([
        REPO_ROOT.parent / "CustomModel" / "llama.cpp" / "convert_hf_to_gguf.py",
        Path("/usr/share/llama.cpp/convert_hf_to_gguf.py"),
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and export Q4_K_M GGUF.")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, default=REPO_ROOT / "merged_model" / "Ministral-3-3B-Icarus")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "merged_model" / "gguf")
    parser.add_argument("--name", default="icarus-base")
    parser.add_argument("--quant", default="Q4_K_M")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--skip-gguf", action="store_true")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from transformers import AutoModelForImageTextToText  # type: ignore

        base_cls = AutoModelForImageTextToText
    except Exception:
        base_cls = AutoModelForCausalLM

    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(f"Loading base model from {args.base_model} ({args.dtype})...")
    try:
        base_model = base_cls.from_pretrained(
            str(args.base_model),
            dtype=torch_dtype,
            device_map="cpu",
            local_files_only=True,
            use_kernels=False,
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(
            str(args.base_model),
            dtype=torch_dtype,
            device_map="cpu",
            local_files_only=True,
        )

    print(f"Loading and merging adapter from {args.adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
    model = model.merge_and_unload()

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.merged_dir), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter_dir), local_files_only=True)
    tokenizer.save_pretrained(str(args.merged_dir))
    print(f"Saved merged model to {args.merged_dir}")

    if args.skip_gguf:
        return

    converter = _find_converter(args.llama_cpp_dir)
    if converter is None:
        print("NOTE: convert_hf_to_gguf.py not found (set LLAMA_CPP_DIR or pass --llama-cpp-dir). Skipping GGUF conversion.")
        return

    quantize_bin = shutil.which("llama-quantize")
    if quantize_bin is None:
        raise SystemExit("llama-quantize not found on PATH.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = args.out_dir / f"{args.name}-f16.gguf"
    quant_path = args.out_dir / f"{args.name}-{args.quant.lower()}.gguf"
    mmproj_path = args.out_dir / f"mmproj-{args.name}-f16.gguf"

    print(f"Converting text weights -> {f16_path}...")
    subprocess.run(
        [str(REPO_ROOT / ".venv" / "bin" / "python"), str(converter), str(args.merged_dir), "--outtype", "f16", "--outfile", str(f16_path)],
        check=True,
    )

    print(f"Converting vision projector -> {mmproj_path}...")
    mmproj_res = subprocess.run(
        [str(REPO_ROOT / ".venv" / "bin" / "python"), str(converter), str(args.merged_dir), "--mmproj", "--outtype", "f16", "--outfile", str(mmproj_path)],
        check=False,
    )
    if mmproj_res.returncode != 0:
        print("WARNING: --mmproj export failed or not required for this converter build; check llama.cpp version.")

    print(f"Quantizing -> {quant_path} ({args.quant})...")
    subprocess.run([quantize_bin, str(f16_path), str(quant_path), args.quant], check=True)
    print(f"Done: {quant_path}")


if __name__ == "__main__":
    main()
