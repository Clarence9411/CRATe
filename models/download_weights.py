"""Resolve and download packaged chimGrinder checkpoints from GitHub Releases."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

RELEASE_TAG = "v0.1.0"
RELEASE_BASE = f"https://github.com/Clarence9411/CRATe/releases/download/{RELEASE_TAG}"

# Logical name → release asset file name
WEIGHT_ASSETS = {
    "chimgrinder_finetuned_best.pt": "chimgrinder_finetuned_best.pt",
    "chimgrinder_mlm_final_6layer.pt": "chimgrinder_mlm_final_6layer.pt",
}

DEFAULT_FINETUNED = "chimgrinder_finetuned_best.pt"


def models_dir() -> Path:
    return Path(__file__).resolve().parent


def weight_url(filename: str) -> str:
    asset = WEIGHT_ASSETS.get(filename, filename)
    return f"{RELEASE_BASE}/{asset}"


def resolve_weight_path(
    checkpoint_path: Optional[str | Path] = None,
    *,
    download: bool = True,
) -> Path:
    """
    Return a local path to a weight file.

    If ``checkpoint_path`` is omitted, use the default fine-tuned filter weight
    under ``models/``. Missing known assets can be fetched from GitHub Releases.
    """
    if checkpoint_path is None or str(checkpoint_path).strip() == "":
        path = models_dir() / DEFAULT_FINETUNED
    else:
        path = Path(checkpoint_path).expanduser()
        if not path.is_absolute():
            # Prefer CWD-relative, then models/ for bare filenames.
            if not path.exists() and path.name == str(path):
                candidate = models_dir() / path.name
                if candidate.exists() or path.name in WEIGHT_ASSETS:
                    path = candidate

    if path.exists():
        return path

    if download and path.name in WEIGHT_ASSETS:
        return download_weight(path.name, dest=path)

    raise FileNotFoundError(
        f"weight file not found: {path}\n"
        f"Place it under models/ or allow download from {weight_url(path.name)}"
    )


def download_weight(filename: str, dest: Optional[Path] = None) -> Path:
    """Download a known release asset into ``models/`` (or ``dest``)."""
    if filename not in WEIGHT_ASSETS:
        raise ValueError(f"unknown weight asset: {filename}; known={list(WEIGHT_ASSETS)}")

    dest = Path(dest) if dest is not None else models_dir() / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    url = weight_url(filename)
    partial = dest.with_suffix(dest.suffix + ".partial")
    print(f"Downloading {filename} ...")
    print(f"  from {url}")
    print(f"  to   {dest}")

    try:
        with urllib.request.urlopen(url, timeout=600) as response:
            total = response.headers.get("Content-Length")
            total_i = int(total) if total and total.isdigit() else None
            downloaded = 0
            chunk = 1024 * 1024
            with open(partial, "wb") as out:
                while True:
                    block = response.read(chunk)
                    if not block:
                        break
                    out.write(block)
                    downloaded += len(block)
                    if total_i:
                        pct = 100.0 * downloaded / total_i
                        print(f"\r  {downloaded / 1e6:.1f} / {total_i / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
                    else:
                        print(f"\r  {downloaded / 1e6:.1f} MB", end="", flush=True)
            print()
    except urllib.error.HTTPError as exc:
        if partial.exists():
            partial.unlink(missing_ok=True)
        raise FileNotFoundError(
            f"failed to download {filename} ({exc.code}). "
            f"Upload the asset to GitHub Release {RELEASE_TAG}, or copy the file to {dest}."
        ) from exc
    except Exception:
        if partial.exists():
            partial.unlink(missing_ok=True)
        raise

    partial.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest
