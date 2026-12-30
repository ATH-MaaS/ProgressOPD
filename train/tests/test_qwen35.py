"""Offline checks for the training prompt format and tokenizer contract."""

import json
from types import SimpleNamespace

import pytest

import qwen35 as Q


def test_media_turn_groups_media_before_text():
    parts = [{"type": "text", "text": "caption"}, {"type": "image_url"}, {"type": "video_url"}]
    assert Q.media_turn_text(parts) == "\n".join([Q.IMAGE_PLACEHOLDER, Q.VIDEO_PLACEHOLDER, "caption"])
    with pytest.raises(ValueError, match="placeholder"):
        Q.media_turn_text([{"type": "audio_url"}])


def test_preflight_checks_both_models(monkeypatch, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda token: 42,
        encode=lambda text, **kwargs: [1, 2, 3] if text == Q.ANSWER_OPEN else [4],
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    student, teacher = tmp_path / "student", tmp_path / "teacher"
    for path in (student, teacher):
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 100}}))
    assert "vocab=100" in Q.preflight(student, teacher)
    (teacher / "config.json").write_text(json.dumps({"vocab_size": 101}))
    with pytest.raises(RuntimeError, match="vocab_size"):
        Q.preflight(student, teacher)
    tokenizer.convert_tokens_to_ids = lambda token: None
    with pytest.raises(RuntimeError, match="special token"):
        Q.verify(tokenizer)
