"""
Build script for fsq-codebase package.

Extracts FSQ head weights from full checkpoints and bundles them.
Supports multiple encoders (CodeT5+, UniXcoder).
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch


def extract_fsq_head(checkpoint_path: Path, output_path: Path) -> dict:
    """
    Extract just the FSQ head weights from a full checkpoint.

    Returns config dict with model info.
    """
    print(f"Loading checkpoint: {checkpoint_path}")

    # Load full checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        state_dict = ckpt

    # Extract only FSQ head keys
    fsq_head_state = {}
    for key, value in state_dict.items():
        if key.startswith("fsq_head."):
            fsq_head_state[key] = value

    if not fsq_head_state:
        raise ValueError(f"No FSQ head weights found in {checkpoint_path}")

    # Save FSQ head only
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fsq_head_state, output_path)

    # Calculate sizes
    full_params = sum(v.numel() for v in state_dict.values())
    fsq_params = sum(v.numel() for v in fsq_head_state.values())

    print(f"  Full checkpoint: {full_params:,} params")
    print(f"  FSQ head only: {fsq_params:,} params")
    print(f"  Saved to: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")

    return fsq_head_state


def build_weights(
    checkpoints: dict[str, Path],
    output_dir: Path,
):
    """
    Build weight bundle from multiple checkpoints.

    Args:
        checkpoints: Dict mapping name -> checkpoint dir path
        output_dir: Output directory for bundled weights
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "version": "1.0.0",
        "models": {},
    }

    for name, ckpt_dir in checkpoints.items():
        ckpt_dir = Path(ckpt_dir)

        # Find checkpoint file
        ckpt_file = None
        for candidate in ["best_model.pt", "recovery.pt", "model_epoch_1.pt"]:
            if (ckpt_dir / candidate).exists():
                ckpt_file = ckpt_dir / candidate
                break

        if ckpt_file is None:
            print(f"WARNING: No checkpoint found in {ckpt_dir}, skipping")
            continue

        # Load config
        config_path = ckpt_dir / "config.json"
        if not config_path.exists():
            print(f"WARNING: No config.json in {ckpt_dir}, skipping")
            continue

        with open(config_path) as f:
            config = json.load(f)

        # Extract FSQ head
        weights_path = output_dir / f"{name}.pt"
        extract_fsq_head(ckpt_file, weights_path)

        # Save config (only essential fields)
        model_config = {
            "encoder": config.get("encoder"),
            "fsq_levels": config.get("fsq_levels", 256),
            "fsq_dim": config.get("fsq_dim", 96),
            "use_layernorm": config.get("use_layernorm", False),
            "pooling": config.get("pooling", "auto"),
        }

        config_out = output_dir / f"{name}.json"
        with open(config_out, "w") as f:
            json.dump(model_config, f, indent=2)

        manifest["models"][name] = {
            "weights": f"{name}.pt",
            "config": f"{name}.json",
            "encoder": model_config["encoder"],
            "fsq_dim": model_config["fsq_dim"],
        }

        print(f"  Config: {config_out}")

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nManifest saved to: {manifest_path}")
    print(f"Models: {list(manifest['models'].keys())}")

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build fsq-codebase weight bundle")
    parser.add_argument(
        "--checkpoints", "-c",
        nargs="+",
        help="Checkpoint dirs in format name:path (e.g., codet5plus:checkpoints/1.3.0-codet5plus-96d)",
    )
    parser.add_argument(
        "--output", "-o",
        default="fsq_codebase/weights",
        help="Output directory for bundled weights",
    )
    parser.add_argument(
        "--default",
        action="store_true",
        help="Use default checkpoint paths",
    )
    args = parser.parse_args()

    if args.default:
        # Default checkpoints
        checkpoints = {
            "codet5plus-96d": Path("checkpoints/1.3.0-codet5plus-96d"),
            "unixcoder-96d": Path("checkpoints/1.3.0-unixcoder"),
        }
    elif args.checkpoints:
        checkpoints = {}
        for spec in args.checkpoints:
            if ":" in spec:
                name, path = spec.split(":", 1)
            else:
                name = Path(spec).name
                path = spec
            checkpoints[name] = Path(path)
    else:
        parser.print_help()
        sys.exit(1)

    output_dir = Path(args.output)
    build_weights(checkpoints, output_dir)

    print("\nDone! To use bundled weights:")
    print("  from fsq_codebase import FSQEmbedder")
    print("  embedder = FSQEmbedder.from_bundled('codet5plus-96d')")


if __name__ == "__main__":
    main()
