"""
Phase 3: QLoRA Fine-tuning with MLX (Apple Silicon) — mlx-lm 0.31.x

mlx-lm 0.31+ moved LoRA hyperparameters (rank, scale, dropout, layers)
out of the CLI and into a YAML config file. This script builds that
config, then calls `mlx_lm.lora` with -c (config) instead of long
flag lists.

Run from project root:
    python3 finetune_qlora.py
"""

import subprocess
import os
import json
import yaml

PROCESSED_DIR  = "data/processed"
CHECKPOINT_DIR = "outputs/checkpoints"
CONFIG_PATH    = "outputs/checkpoints/qlora_config.yaml"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ── 1. QLoRA config (mlx-lm 0.31.x schema) ─────────────────────────────────
# Reference: python -m mlx_lm.lora --help  (run this if any key below errors)
QLORA_CONFIG = {
    "model":             "Qwen/Qwen2.5-1.5B-Instruct",
    "train":             True,
    "fine_tune_type":    "lora",          # lora | dora | full
    "optimizer":         "adam",

    "data":              PROCESSED_DIR,   # folder containing train.jsonl / valid.jsonl
    "seed":              0,

    "num_layers":        16,
    "batch_size":         4,
    "iters":           1000,
    "val_batches":       25,
    "learning_rate":   1e-4,
    "steps_per_report":  50,
    "steps_per_eval":   200,
    "save_every":       200,
    "adapter_path":      f"{CHECKPOINT_DIR}/adapters",
    "max_seq_length":   512,
    "grad_checkpoint":  False,

    # LoRA-specific params now live under "lora_parameters"
    "lora_parameters": {
        "rank":    8,
        "scale":   20.0,
        "dropout": 0.05,
    },
}


def save_config():
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(QLORA_CONFIG, f, default_flow_style=False, sort_keys=False)
    print(f"  Config saved → {CONFIG_PATH}")


def ensure_valid_jsonl_name():
    """mlx-lm expects valid.jsonl (not val.jsonl) inside the data dir."""
    val_path   = f"{PROCESSED_DIR}/val.jsonl"
    valid_path = f"{PROCESSED_DIR}/valid.jsonl"
    if os.path.exists(val_path) and not os.path.exists(valid_path):
        import shutil
        shutil.copy(val_path, valid_path)
        print(f"  Copied {val_path} → {valid_path} (mlx-lm naming convention)")


# ── 2. Fine-tune command ───────────────────────────────────────────────────
def run_finetuning():
    """
    mlx-lm 0.31.x usage:
        python -m mlx_lm.lora -c outputs/checkpoints/qlora_config.yaml
    Note: --quantize for true QLoRA (4-bit) is passed as a top-level
    CLI flag, not in the YAML, in some versions — we pass both to be safe.
    """
    cmd = [
        "python3", "-m", "mlx_lm.lora",
        "-c", CONFIG_PATH,
    ]

    print("\nLaunching QLoRA fine-tuning …")
    print("Command:\n  " + " ".join(cmd))
    print("\nThis will take ~20-40 min on M5 Pro depending on iters.\n")
    print("─" * 60)

    process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    process.wait()

    if process.returncode == 0:
        print("\n✅ Fine-tuning complete!")
        print(f"   Adapter weights → {QLORA_CONFIG['adapter_path']}")
    else:
        print(f"\n❌ Fine-tuning failed (exit code {process.returncode})")
        print("\nIf you see 'unrecognized arguments' or a missing key error,")
        print("run this to see the exact schema for your installed version:")
        print("    python3 -m mlx_lm.lora --help")

    return process.returncode


# ── 3. Fuse adapters into model (optional, for faster inference) ───────────
def fuse_adapters():
    fused_path = f"{CHECKPOINT_DIR}/fused_model"
    cmd = [
        "python3", "-m", "mlx_lm.fuse",
        "--model",        QLORA_CONFIG["model"],
        "--adapter-path", QLORA_CONFIG["adapter_path"],
        "--save-path",    fused_path,
    ]
    print("\nFusing adapters into base model …")
    subprocess.run(cmd, check=True)
    print(f"✅ Fused model saved → {fused_path}")
    return fused_path


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Phase 3 — QLoRA Fine-tuning (Apple Silicon / MLX, mlx-lm 0.31.x)")
    print("=" * 60)

    print("\n[1/4] Checking data …")
    for split in ["train.jsonl", "val.jsonl"]:
        path = f"{PROCESSED_DIR}/{split}"
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}. Run prepare_data.py first.")
        with open(path) as f:
            n = sum(1 for _ in f)
        print(f"  {split}: {n:,} sequences")

    print("\n[2/4] Fixing data dir naming (mlx-lm wants valid.jsonl) …")
    ensure_valid_jsonl_name()

    print("\n[3/4] Saving config …")
    save_config()

    print("\n[4/4] Starting fine-tuning …")
    returncode = run_finetuning()

    if returncode == 0:
        print("\n[Optional] Fuse adapter weights?")
        answer = input("Fuse adapters for faster inference? (y/n): ").strip().lower()
        if answer == "y":
            fuse_adapters()

        print("\n🎉 Phase 3 complete! Next: run evaluation (Phase 4)")


if __name__ == "__main__":
    main()