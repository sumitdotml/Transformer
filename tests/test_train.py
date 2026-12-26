import os
from pathlib import Path

import pytest
import torch
from datasets import Dataset

from transformer import simplified_model, train
from transformer.config import get_config, latest_weights_file_path


@pytest.fixture
def small_run(monkeypatch, tmp_path, tokenizer_path):
    """
    Runs train.main() in tmp_path with a 1-layer model and 10 made-up sentence pairs.
    """
    pairs = [{"translation": {"en": "a b c", "ja": "d e"}}] * 10
    settings = get_config() | {
        "d_model": 16,
        "num_heads": 2,
        "num_layers": 1,
        "d_ff": 32,
        "max_seq_len": 8,
        "num_workers": 0,
        "language_pairs": {},
        "root_dir": str(tmp_path),
        "model_folder": str(tmp_path / "weights"),
    }
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "get_config", lambda: dict(settings))
    for module in (train, simplified_model):
        monkeypatch.setattr(module, "get_device_config", lambda: torch.device("cpu"))
    monkeypatch.setattr(train, "load_dataset", lambda *a, **k: Dataset.from_list(pairs))
    monkeypatch.setattr(
        simplified_model,
        "get_language_tokenizer",
        lambda config: simplified_model.AutoTokenizer.from_pretrained(tokenizer_path),
    )

    def run(*args):
        monkeypatch.setattr("sys.argv", ["train", *args])
        train.main()

    return run


def test_training_ends_with_the_weights_of_the_best_epoch(
    small_run, monkeypatch, tmp_path
):
    val_losses = iter([3.0, 2.0, 1.0, 4.0])
    monkeypatch.setattr(train, "evaluate", lambda *args: next(val_losses))
    # listing the oldest file first, which any file system is free to do
    in_name_order = Path.glob
    monkeypatch.setattr(Path, "glob", lambda *args: sorted(in_name_order(*args)))

    small_run("--epochs", "4")

    final = torch.load(tmp_path / "weights" / "transformer_final.pt")
    best = torch.load(tmp_path / "weights" / "transformer_3.pt")
    assert all(torch.equal(final[name], best[name]) for name in best)


def test_training_can_resume_from_a_checkpoint(small_run, tmp_path, capsys):
    small_run("--epochs", "1")
    checkpoint = next(tmp_path.rglob("best_checkpoint_*_epoch_1.pt"))

    small_run("--epochs", "2", "--resume", str(checkpoint))

    output = capsys.readouterr().out
    assert "Error loading checkpoint" not in output
    assert "Resuming from epoch 2" in output


def test_the_example_translation_reads_from_the_source_language(small_run, capsys):
    small_run("--epochs", "1", "--lang-pair", "ja-en")

    assert "ja: d e" in capsys.readouterr().out


def test_padding_does_not_count_towards_the_loss(config):
    model = simplified_model.build_transformer(config).eval()
    criterion = torch.nn.NLLLoss(ignore_index=0)
    sentence = [2, 5, 6, 3]

    short = {"src_text": ["a b"], "tgt_tokens": torch.tensor([sentence])}
    padded = {"src_text": ["a b"], "tgt_tokens": torch.tensor([sentence + [0, 0]])}

    assert train.evaluate(model, [short], criterion, "cpu") == pytest.approx(
        train.evaluate(model, [padded], criterion, "cpu")
    )


def test_the_latest_weights_are_the_most_recently_saved_ones(tmp_path):
    for age, epoch in enumerate(["10", "9", "8"]):
        path = tmp_path / f"transformer_{epoch}.pt"
        path.touch()
        os.utime(path, (100 - age, 100 - age))

    latest = latest_weights_file_path(
        {"model_folder": str(tmp_path), "model_basename": "transformer_"}
    )

    assert latest == str(tmp_path / "transformer_10.pt")
