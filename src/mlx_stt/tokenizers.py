from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import _tinysegmenter

_TOKENIZER_HOME = Path(
    os.environ.get("MLX_STT_TOKENIZER_HOME") or (Path.home() / ".mlx-stt" / "tokenizers")
).expanduser()
_SITE_PACKAGES = _TOKENIZER_HOME / "site-packages"
_INDEX_BASE = os.environ.get("MLX_STT_PIP_INDEX_URL", "https://pypi.org/simple").rstrip("/")
_JAPANESE_WHEELS = ("nagisa", "dynet38", "cython", "six")
_READY_MARKER = ".mlx-stt-tokenizers.json"
_LOCK_NAME = ".install.lock"
_PROVISION_VERSION = 2

_nagisa = None
_nagisa_tried = False
_tiny = None
_ko_tokenizer = None
_ko_tried = False
_patched = False


def _log(message: str) -> None:
    print(f"mlx-stt: {message}", file=sys.stderr)


def _add_tokenizer_path() -> None:
    if _SITE_PACKAGES.is_dir():
        resolved = str(_SITE_PACKAGES.resolve())
        if resolved not in sys.path:
            sys.path.append(resolved)


def _wheel_score(filename: str) -> int | None:
    if not filename.lower().endswith(".whl"):
        return None
    parts = filename[:-4].split("-")
    if len(parts) < 3:
        return None
    py_tag, abi_tag, plat_tag = parts[-3], parts[-2], parts[-1]
    py_tags = py_tag.split(".")
    abi_tags = abi_tag.split(".")
    plat_tags = plat_tag.split(".")
    wanted_py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if not any(tag == "any" or ("macosx" in tag and ("arm64" in tag or "universal2" in tag)) for tag in plat_tags):
        return None
    score = 0
    if wanted_py in py_tags:
        score += 4
    if wanted_py in abi_tags or "abi3" in abi_tags:
        score += 2
    if "none" in abi_tags:
        score += 1
    if any("arm64" in tag for tag in plat_tags):
        score += 3
    elif any("universal2" in tag for tag in plat_tags):
        score += 2
    if any(tag in {"py3", "py2.py3", f"py{sys.version_info.major}{sys.version_info.minor}"} for tag in py_tags):
        score += 1
    return score if score > 0 else None


def _wheel_version(filename: str):
    parts = filename[:-4].split("-")
    if len(parts) < 3:
        return ()
    try:
        from packaging.version import parse

        return parse(parts[1])
    except Exception:
        return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[._]", parts[1]))


def _pick_wheel(package: str) -> tuple[str, str]:
    index_url = f"{_INDEX_BASE}/{package}/"
    with urllib.request.urlopen(index_url, timeout=30) as response:
        html = response.read().decode("utf-8", "replace")
    best: tuple[int, object, str, str] | None = None
    for href in re.findall(r'href=["\']([^"\']+)["\']', html):
        href = href.split("#", 1)[0]
        if not href.lower().endswith(".whl"):
            continue
        filename = urllib.parse.unquote(href.rsplit("/", 1)[-1])
        score = _wheel_score(filename)
        if score is None:
            continue
        url = urllib.parse.urljoin(index_url, href)
        version = _wheel_version(filename)
        if best is None or score > best[0] or (score == best[0] and version > best[1]):
            best = (score, version, url, filename)
    if best is None:
        raise RuntimeError(f"no compatible wheel found for {package}")
    return best[2], best[3]


def _download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def _install_wheel(wheel_path: Path) -> None:
    _SITE_PACKAGES.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.infolist():
            name = member.filename
            if ".data/" in name:
                tail = name.split(".data/", 1)[1]
                relocated = None
                for prefix in ("purelib/", "platlib/"):
                    if tail.startswith(prefix):
                        relocated = tail[len(prefix):]
                        break
                if relocated is None:
                    continue
                name = relocated
            target = _SITE_PACKAGES / name
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)


class _InstallLock:
    def __enter__(self):
        _TOKENIZER_HOME.mkdir(parents=True, exist_ok=True)
        self.path = _TOKENIZER_HOME / _LOCK_NAME
        import time

        deadline = time.monotonic() + 120
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                return self
            except FileExistsError:
                if time.monotonic() > deadline:
                    return self
                time.sleep(0.2)

    def __exit__(self, *exc):
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _import_nagisa():
    try:
        import nagisa

        return nagisa
    except Exception as exc:
        _log(f"nagisa import failed: {exc}")
        return None


def ensure_japanese_runtime() -> bool:
    _add_tokenizer_path()
    if _import_nagisa() is not None:
        return True
    with _InstallLock():
        _add_tokenizer_path()
        if _import_nagisa() is not None:
            return True
        marker = _SITE_PACKAGES / _READY_MARKER
        if marker.exists():
            try:
                data = json.loads(marker.read_text())
            except Exception:
                data = {}
            if data.get("packages") == list(_JAPANESE_WHEELS) and data.get("provision") == _PROVISION_VERSION:
                return False
        try:
            for package in _JAPANESE_WHEELS:
                _log(f"downloading {package} for Japanese word timestamps")
                url, filename = _pick_wheel(package)
                with tempfile.TemporaryDirectory(prefix="mlx-stt-wheel-") as tmp:
                    wheel = Path(tmp) / filename
                    _download(url, wheel)
                    _install_wheel(wheel)
            _SITE_PACKAGES.mkdir(parents=True, exist_ok=True)
            (_SITE_PACKAGES / _READY_MARKER).write_text(
                json.dumps({"packages": list(_JAPANESE_WHEELS), "provision": _PROVISION_VERSION})
            )
            _add_tokenizer_path()
            _log("Japanese tokenizer runtime is ready")
            return _import_nagisa() is not None
        except Exception as exc:
            _log(f"Japanese tokenizer download failed: {exc}; using fallback tokenizer")
            return False


def _nagisa_module():
    global _nagisa, _nagisa_tried
    if _nagisa_tried:
        return _nagisa
    _nagisa_tried = True
    _add_tokenizer_path()
    _nagisa = _import_nagisa()
    if _nagisa is None and ensure_japanese_runtime():
        _add_tokenizer_path()
        _nagisa = _import_nagisa()
    return _nagisa


def _tiny_segmenter():
    global _tiny
    if _tiny is None:
        _tiny = _tinysegmenter.TinySegmenter()
    return _tiny


def japanese_words(text: str) -> list[str]:
    module = _nagisa_module()
    if module is not None:
        return list(module.tagging(text).words)
    return _tiny_segmenter().tokenize(text)


def _korean_tokenizer():
    global _ko_tokenizer, _ko_tried
    if _ko_tried:
        return _ko_tokenizer
    _ko_tried = True
    try:
        from soynlp.tokenizer import LTokenizer

        _ko_tokenizer = LTokenizer()
    except Exception:
        _ko_tokenizer = None
    return _ko_tokenizer


def korean_words(text: str) -> list[str]:
    tokenizer = _korean_tokenizer()
    if tokenizer is not None:
        return list(tokenizer.tokenize(text))
    return text.split()


def _tokenize_japanese(self, text: str) -> list[str]:
    tokens = []
    for word in japanese_words(text):
        cleaned = self.clean_token(word)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def _tokenize_korean(self, text: str) -> list[str]:
    tokens = []
    for word in korean_words(text):
        cleaned = self.clean_token(word)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def install_align_patches() -> None:
    global _patched
    if _patched:
        return
    try:
        from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import ForceAlignProcessor
    except Exception:
        return
    ForceAlignProcessor.tokenize_japanese = _tokenize_japanese
    ForceAlignProcessor.tokenize_korean = _tokenize_korean
    _patched = True
