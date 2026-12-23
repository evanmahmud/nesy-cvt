#!/usr/bin/env python3
"""Push NeSy-CVT model card, architecture figures, and (optionally) checkpoints to Hugging Face Hub.

Safe modes:
  - ``card-and-figure`` (default): Updates ONLY ``README.md``, ``architecture_overview.svg``,
    and ``architecture_overview.png`` on the Hub without overwriting ``nesy_cvt/`` or breaking
    existing legacy ``pytorch_model.bin`` checkpoints.
  - ``full``: Uploads the model card, architecture figures, current ``src/nesy_cvt/`` package,
    and trained checkpoints from ``--checkpoints-dir``.

Usage:
  python tools/update_hf_hub.py --repo-id evanmahmud/nesy-cvt
  python tools/update_hf_hub.py --repo-id evanmahmud/nesy-cvt --mode full --checkpoints-dir /path/to/export
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update NeSy-CVT assets on Hugging Face Hub.")
    parser.add_argument(
        "--repo-id",
        default="evanmahmud/nesy-cvt",
        help="Target Hugging Face model repo ID (default: evanmahmud/nesy-cvt).",
    )
    parser.add_argument(
        "--mode",
        choices=("card-and-figure", "full"),
        default="card-and-figure",
        help=(
            "Upload mode: 'card-and-figure' updates README.md + architecture_overview.{svg,png} "
            "safely without touching existing checkpoints; 'full' uploads a complete staged folder."
        ),
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=None,
        help="Staged folder containing new checkpoints/code (required for --mode full).",
    )
    parser.add_argument(
        "--commit-message",
        default="Update NeSy-CVT model card and new 4-stage architecture diagram",
        help="Hugging Face commit message.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be uploaded without making network calls.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    model_card = repo_root / "docs" / "huggingface_model_card.md"
    hero_banner = repo_root / "docs" / "figures" / "hero_banner.svg"
    arch_svg = repo_root / "docs" / "figures" / "architecture_overview.svg"
    arch_png = repo_root / "docs" / "figures" / "architecture_overview.png"

    for required in (model_card, hero_banner, arch_svg, arch_png):
        if not required.is_file():
            raise FileNotFoundError(f"Required file missing: {required}")

    if args.mode == "card-and-figure":
        uploads = [
            (model_card, "README.md"),
            (hero_banner, "hero_banner.svg"),
            (arch_svg, "architecture_overview.svg"),
            (arch_png, "architecture_overview.png"),
        ]
        if args.dry_run:
            print(f"[DRY RUN] Would upload to {args.repo_id}:")
            for src, dst in uploads:
                print(f"  {src} -> {dst} ({src.stat().st_size:,} bytes)")
            return

        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        operations = [
            CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src))
            for src, dst in uploads
        ]
        info = api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=operations,
            commit_message=args.commit_message,
        )
        print(f"Successfully updated {args.repo_id}!")
        print(f"Commit URL: {info.commit_url}")
        return

    # Full mode: upload staged checkpoints + model card + figures
    if args.checkpoints_dir is None or not args.checkpoints_dir.is_dir():
        raise ValueError("--checkpoints-dir must point to an existing staged export directory for --mode full.")

    if args.dry_run:
        print(f"[DRY RUN] Would upload folder {args.checkpoints_dir} + updated card/figures to {args.repo_id}")
        return

    import shutil
    from huggingface_hub import HfApi

    shutil.copy2(model_card, args.checkpoints_dir / "README.md")
    shutil.copy2(arch_svg, args.checkpoints_dir / "architecture_overview.svg")
    shutil.copy2(arch_png, args.checkpoints_dir / "architecture_overview.png")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=str(args.checkpoints_dir),
        repo_type="model",
        ignore_patterns=["**/__pycache__/**", "**/*.pyc"],
        commit_message=args.commit_message,
    )
    print(f"Successfully pushed full export to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
