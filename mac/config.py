"""Settings: recipe.toml defaults, local.toml overrides for this Mac, then upper-case environment variables."""

from __future__ import annotations

import os
import re
import shlex
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPE_TOML = ROOT / "recipe.toml"
LOCAL_TOML = ROOT / "local.toml"

VALID_PROFILES = ("chat", "reference")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
MAX_NATIVE_CONTEXT = 1048576


def _parse_bool(raw: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


@dataclass
class Settings:
    # [model]
    repo: str = ""
    revision: str = ""
    served_name: str = ""
    model_dir: str = ""
    drafter_repo: str = ""
    drafter_revision: str = ""

    # [engine]
    tensorfold_repo: str = ""
    tensorfold_branch: str = ""
    tensorfold_sha: str = ""
    tensorfold_src: str = ""
    zig: str = ""
    binary: str = ""
    lib_dir: str = ""
    build_grammar: bool = True
    build_codecs: bool = True
    install_pdfium: bool = True

    # [local]
    host: str = "0.0.0.0"
    port: int = 8888
    hf_cache: str = "~/.cache/huggingface"
    tf_cache: str = "~/.cache/tensorfold-muse-glimmer-15-30b-exl3-m5-ultra"

    # [serve]
    profile: str = "chat"
    vision: bool = True
    vision_pdf: bool = True
    vision_image_tokens: int = 4096
    vision_max_images: int = 4
    vision_urls: bool = False
    context: int = 1048576
    parallel: int = 2
    drafts: bool = True
    drafter: str = ""
    max_tokens: int = 16384
    temperature: str = "1.0"
    top_p: str = "0.95"
    top_k: int = 64
    prompt_cache_gib: float = 16.0
    keep_warm: int = 86400
    loop_guard: bool = False
    dashboard: bool = False
    api_key: str = "apikey"
    extra_args: str = ""
    extra_env: str = ""
    min_ram_gib: int = 32

    @staticmethod
    def path(raw: str) -> Path:
        return Path(raw).expanduser()

    @property
    def hf_cache_dir(self) -> Path:
        return self.path(self.hf_cache)

    @property
    def tf_cache_dir(self) -> Path:
        return self.path(self.tf_cache)

    @property
    def staged_model_dir(self) -> Path:
        if self.model_dir:
            return self.path(self.model_dir)
        return (
            self.hf_cache_dir
            / "hub"
            / f"models--{self.repo.replace('/', '--')}"
            / "snapshots"
            / self.revision
        )

    @property
    def staged_drafter_dir(self) -> Path | None:
        if self.drafter.strip():
            return self.path(self.drafter.strip())
        if self.drafter_repo.strip() and self.drafter_revision.strip():
            return (
                self.hf_cache_dir
                / "hub"
                / f"models--{self.drafter_repo.replace('/', '--')}"
                / "snapshots"
                / self.drafter_revision
            )
        return None

    @property
    def binary_path(self) -> Path:
        if self.binary:
            return self.path(self.binary)
        return (
            self.tf_cache_dir
            / "builds"
            / f"{self.tensorfold_sha[:12]}-metal"
            / "zig-out"
            / "native"
            / "bin"
            / "tensorfold-native"
        )

    @property
    def pid_file(self) -> Path:
        return self.tf_cache_dir / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.tf_cache_dir / "server.log"

    @property
    def effective_drafts(self) -> bool:
        return self.drafts and self.profile != "reference"

    def serve_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.lib_dir:
            ld = self.path(self.lib_dir)
            if (ld / "libtfgrammar.dylib").is_file():
                env["TENSORFOLD_LIBTFGRAMMAR"] = str(ld / "libtfgrammar.dylib")
            if self.vision and (ld / "libturbojpeg.0.dylib").is_file():
                env["TENSORFOLD_LIBTURBOJPEG"] = str(ld / "libturbojpeg.0.dylib")
            if self.vision and (ld / "libwebpdecoder.3.dylib").is_file():
                env["TENSORFOLD_LIBWEBP"] = str(ld / "libwebpdecoder.3.dylib")
            if self.vision and self.vision_pdf and (ld / "libpdfium.dylib").is_file():
                env["TENSORFOLD_LIBPDFIUM"] = str(ld / "libpdfium.dylib")
            if self.vision and (ld / "libtfvideo.dylib").is_file():
                env["TENSORFOLD_LIBTFVIDEO"] = str(ld / "libtfvideo.dylib")
        if self.extra_env.strip():
            for token in shlex.split(self.extra_env):
                if "=" not in token:
                    raise ValueError(f"extra_env token must be KEY=VAL: {token!r}")
                k, v = token.split("=", 1)
                env[k] = v
        return env

    def serve_args(self) -> list[str]:
        args = [
            str(self.binary_path),
            "serve",
            str(self.staged_model_dir),
            "--name",
            self.served_name,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--context",
            str(self.context),
            "--parallel",
            str(self.parallel),
            "--prompt-cache-gib",
            f"{self.prompt_cache_gib:g}",
        ]
        if not self.effective_drafts:
            args.append("--no-drafts")
        elif self.staged_drafter_dir is not None:
            args.extend(["--drafter", str(self.staged_drafter_dir)])
        if self.vision:
            args.extend([
                "--vision",
                "--vision-image-tokens",
                str(self.vision_image_tokens),
                "--vision-max-images",
                str(self.vision_max_images),
            ])
            if self.vision_pdf:
                args.append("--vision-pdf")
            if self.vision_urls:
                args.append("--vision-urls")
        if self.max_tokens > 0:
            args.extend(["--max-tokens", str(self.max_tokens)])
        if self.keep_warm > 0:
            args.extend(["--keep-warm", str(self.keep_warm)])
        if self.temperature.strip():
            args.extend(["--temperature", self.temperature.strip()])
        if self.top_p.strip():
            args.extend(["--top-p", self.top_p.strip()])
        if self.top_k > 0:
            args.extend(["--top-k", str(self.top_k)])
        if self.loop_guard:
            args.append("--loop-guard")
        if self.dashboard:
            args.append("--dashboard")
        if self.api_key:
            args.extend(["--api-key", self.api_key])
        if self.extra_args.strip():
            args.extend(shlex.split(self.extra_args))
        return args

    def summary(self) -> str:
        if not self.effective_drafts:
            draft_label = "off (--no-drafts)"
        elif self.drafter.strip():
            draft_label = f"DFlash-2 ({self.path(self.drafter.strip()).name})"
        elif self.drafter_repo.strip():
            draft_label = f"DFlash-2 ({self.drafter_repo}@{self.drafter_revision[:12]})"
        else:
            draft_label = "off"
        if self.vision:
            pdf_tag = "+PDF" if self.vision_pdf else ""
            vision_label = f"on{pdf_tag} ({self.vision_image_tokens} tok, max {self.vision_max_images} imgs)"
        else:
            vision_label = "off"
        return "\n".join([
            f"model:   {self.repo}@{self.revision[:12]} ({self.served_name})",
            f"engine:  {self.tensorfold_branch}@{self.tensorfold_sha[:12]} (Apple Silicon Metal 4 NAX EXL3 4bpw-mcg)",
            f"serve:   http://{self.host}:{self.port}/v1  context={self.context}  parallel={self.parallel}  vision={vision_label}  drafts={draft_label}",
        ])


def _apply_toml(target: dict[str, object], path: Path) -> None:
    if not path.is_file():
        return
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"{path}: expected table for [{section}]")
        for key, val in values.items():
            target[key] = val


def load(
    recipe_path: Path = RECIPE_TOML,
    local_path: Path = LOCAL_TOML,
    environ: dict[str, str] | None = None,
) -> Settings:
    raw: dict[str, object] = {}
    _apply_toml(raw, recipe_path)
    _apply_toml(raw, local_path)
    env = os.environ if environ is None else environ

    field_map = {f.name: f for f in fields(Settings)}
    unknown = sorted(set(raw) - set(field_map))
    if unknown:
        raise ValueError(f"unknown recipe keys: {', '.join(unknown)}")

    kwargs: dict[str, object] = {}
    for name, f in field_map.items():
        env_key = name.upper()
        if env_key in env:
            val_str = env[env_key]
            if f.type == "bool":
                kwargs[name] = _parse_bool(val_str)
            elif f.type == "int":
                kwargs[name] = int(val_str)
            elif f.type == "float":
                kwargs[name] = float(val_str)
            else:
                kwargs[name] = val_str
        elif name in raw:
            val = raw[name]
            if f.type == "float" and isinstance(val, int) and not isinstance(val, bool):
                val = float(val)
            kwargs[name] = val

    return Settings(**kwargs)


def validate(s: Settings) -> list[str]:
    problems: list[str] = []
    if not s.repo:
        problems.append("model.repo must be set")
    if not s.model_dir and not HEX40.match(s.revision):
        problems.append(f"model.revision must be a 40-char git SHA (got {s.revision!r})")
    if s.effective_drafts and not s.drafter.strip() and s.drafter_repo.strip() and not HEX40.match(s.drafter_revision):
        problems.append(f"model.drafter_revision must be a 40-char git SHA (got {s.drafter_revision!r})")
    if not s.served_name:
        problems.append("model.served_name must be set")
    if not s.binary and not HEX40.match(s.tensorfold_sha):
        problems.append(f"engine.tensorfold_sha must be a 40-char git SHA (got {s.tensorfold_sha!r})")
    if s.profile not in VALID_PROFILES:
        problems.append(f"serve.profile must be one of {VALID_PROFILES} (got {s.profile!r})")
    if s.vision_pdf and not s.vision:
        problems.append("serve.vision_pdf requires serve.vision = true")
    if not (1 <= s.context <= MAX_NATIVE_CONTEXT):
        problems.append(f"serve.context must be between 1 and {MAX_NATIVE_CONTEXT} (got {s.context})")
    if not (1 <= s.parallel <= 8):
        problems.append(f"serve.parallel must be between 1 and 8 (got {s.parallel})")
    if not (1 <= s.port <= 65535):
        problems.append(f"local.port must be between 1 and 65535 (got {s.port})")
    if s.prompt_cache_gib < 0:
        problems.append(f"serve.prompt_cache_gib must be >= 0 (got {s.prompt_cache_gib})")
    try:
        _ = s.serve_env()
    except ValueError as exc:
        problems.append(str(exc))
    return problems
