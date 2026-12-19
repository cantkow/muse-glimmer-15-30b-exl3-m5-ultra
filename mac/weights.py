"""Download pinned Hugging Face snapshots for Muse-Glimmer-1.5-30B EXL3 4bpw-mcg and its DFlash-2 drafter."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .config import Settings


def _hf_cmd() -> str:
    for cand in ("hf", "huggingface-cli"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("neither `hf` nor `huggingface-cli` found on PATH (pip install -U huggingface_hub)")


def _snapshot_path(s: Settings, repo: str, revision: str) -> Path:
    return s.hf_cache_dir / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _hf_download(s: Settings, repo: str, revision: str) -> Path:
    tool = _hf_cmd()
    env = os.environ.copy()
    env["HF_HOME"] = str(s.hf_cache_dir)
    cmd = [tool, "download", repo, "--revision", revision]
    subprocess.run(cmd, env=env, check=True, text=True, capture_output=False)
    snap = _snapshot_path(s, repo, revision)
    if not snap.is_dir():
        raise RuntimeError(f"expected Hugging Face snapshot at {snap} after download")
    return snap


def ensure_staged(s: Settings, *, download: bool = True) -> Path:
    if s.model_dir:
        p = s.path(s.model_dir)
        for name in ("config.json", "tokenizer.json"):
            if not (p / name).is_file():
                raise RuntimeError(f"model_dir missing {name}: {p}")
        return p

    snap = _snapshot_path(s, s.repo, s.revision)
    if not ((snap / "config.json").is_file() and (snap / "tokenizer.json").is_file()):
        if not download:
            raise RuntimeError(f"target snapshot missing at {snap}; run `python3 -m mac download`")
        snap = _hf_download(s, s.repo, s.revision)
    return snap


def ensure_drafter_staged(s: Settings, *, download: bool = True) -> Path | None:
    if not s.effective_drafts:
        return None
    if s.drafter.strip():
        p = s.path(s.drafter.strip())
        for name in ("config.json", "model.safetensors"):
            if not (p / name).is_file():
                raise RuntimeError(f"drafter dir missing {name}: {p}")
        return p
    if not s.drafter_repo.strip():
        return None

    snap = _snapshot_path(s, s.drafter_repo, s.drafter_revision)
    if not ((snap / "config.json").is_file() and (snap / "model.safetensors").is_file()):
        if not download:
            raise RuntimeError(f"drafter snapshot missing at {snap}; run `python3 -m mac download`")
        snap = _hf_download(s, s.drafter_repo, s.drafter_revision)
    return snap
