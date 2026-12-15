import zipfile

from mlx_stt import tokenizers


def test_korean_words_falls_back_to_whitespace(monkeypatch):
    monkeypatch.setattr(tokenizers, "_korean_tokenizer", lambda: None)
    assert tokenizers.korean_words("안녕 하세요.") == ["안녕", "하세요."]


def test_japanese_words_falls_back_to_tinysegmenter(monkeypatch):
    monkeypatch.setattr(tokenizers, "_nagisa_module", lambda: None)
    text = "こんにちは。"
    assert tokenizers.japanese_words(text) == tokenizers._tiny_segmenter().tokenize(text)


def test_wheel_score_prefers_compatible_macos_arm64():
    assert tokenizers._wheel_score("nagisa-0.3.2-cp312-cp312-macosx_11_0_arm64.whl") > 0
    assert tokenizers._wheel_score("foo-1.0-py3-none-any.whl") > 0
    assert tokenizers._wheel_score("foo-1.0-cp312-cp312-manylinux_2_17_x86_64.whl") is None
    assert tokenizers._wheel_score("not-a-wheel.txt") is None


def test_ensure_japanese_runtime_installs_wheels(monkeypatch, tmp_path):
    site_packages = tmp_path / "site-packages"
    monkeypatch.setattr(tokenizers, "_TOKENIZER_HOME", tmp_path)
    monkeypatch.setattr(tokenizers, "_SITE_PACKAGES", site_packages)
    imports = iter([None, None, object()])
    monkeypatch.setattr(tokenizers, "_import_nagisa", lambda: next(imports, None))
    monkeypatch.setattr(
        tokenizers,
        "_pick_wheel",
        lambda package: (f"https://example.test/{package}.whl", f"{package}-1.0-cp312-cp312-macosx_11_0_arm64.whl"),
    )

    def fake_download(url, destination):
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("nagisa/__init__.py", "")

    monkeypatch.setattr(tokenizers, "_download", fake_download)

    assert tokenizers.ensure_japanese_runtime() is True
    assert (site_packages / "nagisa" / "__init__.py").exists()
    assert (site_packages / tokenizers._READY_MARKER).exists()


def test_install_align_patches_is_idempotent():
    tokenizers.install_align_patches()
    tokenizers.install_align_patches()
    assert tokenizers._patched is True
    from mlx_audio.stt.models.qwen3_asr.qwen3_forced_aligner import ForceAlignProcessor

    assert ForceAlignProcessor.tokenize_japanese.__name__ == "_tokenize_japanese"
    assert ForceAlignProcessor.tokenize_korean.__name__ == "_tokenize_korean"
