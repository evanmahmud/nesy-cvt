"""Create checksummed, GitHub Release-sized archives of benchmark runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import zipfile
from pathlib import Path


GITHUB_RELEASE_ASSET_LIMIT = 2 * 1024**3
RUNS_TO_ARCHIVE = (
    "cifar100-taxonomy-family",
    "cifar100-final-benchmark",
    "cifar100-paper-v2-preflight",
)


def files_below(path: Path) -> list[Path]:
    return sorted(file for file in path.rglob("*") if file.is_file())


def add_tree(archive: zipfile.ZipFile, files: list[Path], base: Path) -> None:
    for path in files:
        archive.write(path, path.relative_to(base).as_posix())


def write_archive(output: Path, files: list[Path], base: Path) -> dict[str, object]:
    uncompressed = sum(path.stat().st_size for path in files)
    if uncompressed >= GITHUB_RELEASE_ASSET_LIMIT:
        raise ValueError(f"Archive would reach GitHub's per-asset limit: {output.name}")

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        add_tree(archive, files, base)

    if output.stat().st_size >= GITHUB_RELEASE_ASSET_LIMIT:
        output.unlink()
        raise ValueError(f"Archive exceeds GitHub's per-asset limit: {output.name}")
    with zipfile.ZipFile(output) as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise IOError(f"ZIP integrity check failed for {output.name}: {bad_file}")

    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "asset": output.name,
        "bytes": output.stat().st_size,
        "file_count": len(files),
        "sha256": digest.hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo.resolve()
    runs = repo / "runs"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_paths = [runs / name for name in (*RUNS_TO_ARCHIVE, "cifar100-5fold-2epoch")]
    missing = [str(path) for path in run_paths if not path.is_dir()]
    if missing:
        parser.error("Missing benchmark run directories: " + ", ".join(missing))

    archives: list[dict[str, object]] = []
    for run_name in RUNS_TO_ARCHIVE:
        run_dir = runs / run_name
        files = files_below(run_dir)
        archive_name = f"{run_name}.zip"
        record = write_archive(output_dir / archive_name, files, runs)
        archives.append(record)
        print(f"Created {record['asset']} ({record['bytes']} bytes; {record['file_count']} files)", flush=True)

    pilot_dir = runs / "cifar100-5fold-2epoch"
    model_dirs = sorted(path for path in pilot_dir.iterdir() if path.is_dir())
    if len(model_dirs) != 22:
        parser.error(f"Expected 22 model directories in {pilot_dir}, found {len(model_dirs)}")

    for model_dir in model_dirs:
        if model_dir.name == "wide_resnet28x10_cifar":
            fold_dirs = sorted(path for path in model_dir.iterdir() if path.is_dir())
            if len(fold_dirs) != 5:
                parser.error(f"Expected 5 folds for {model_dir.name}, found {len(fold_dirs)}")
            for fold_dir in fold_dirs:
                files = files_below(fold_dir)
                archive_name = f"cifar100-5fold-2epoch-{model_dir.name}-{fold_dir.name}.zip"
                record = write_archive(output_dir / archive_name, files, pilot_dir)
                archives.append(record)
                print(f"Created {record['asset']} ({record['bytes']} bytes; {record['file_count']} files)", flush=True)
        else:
            files = files_below(model_dir)
            archive_name = f"cifar100-5fold-2epoch-{model_dir.name}.zip"
            record = write_archive(output_dir / archive_name, files, pilot_dir)
            archives.append(record)
            print(f"Created {record['asset']} ({record['bytes']} bytes; {record['file_count']} files)", flush=True)

    # Preserve run-level logs, fold definitions, and GPU telemetry alongside the model archives.
    top_level_files = sorted(path for path in pilot_dir.iterdir() if path.is_file())
    if top_level_files:
        archive_name = "cifar100-5fold-2epoch-run-metadata.zip"
        record = write_archive(output_dir / archive_name, top_level_files, pilot_dir)
        archives.append(record)
        print(f"Created {record['asset']} ({record['bytes']} bytes; {record['file_count']} files)", flush=True)

    manifest_path = output_dir / "SHA256SUMS.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("asset", "bytes", "file_count", "sha256"))
        writer.writeheader()
        writer.writerows(archives)
    print(f"Manifest: {manifest_path}", flush=True)
    print(f"Assets: {len(archives)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
