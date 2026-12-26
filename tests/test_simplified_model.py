import torch
import torch.nn as nn

from transformer.simplified_model import Decoder, build_transformer


def make_decoder():
    return Decoder(
        d_model=16, vocab_size=30, seq_len=16, n_layers=2, h=2, d_ff=32, dropout=0.0
    ).eval()


def test_changing_a_later_target_token_does_not_change_earlier_outputs():
    decoder = make_decoder()
    encoder_output = torch.randn(1, 3, 16)
    target = torch.tensor([[5, 6, 7, 8, 9]])
    changed = torch.tensor([[5, 6, 7, 8, 20]])

    before = decoder(target, encoder_output, None, decoder.create_target_mask(target))
    after = decoder(changed, encoder_output, None, decoder.create_target_mask(changed))

    torch.testing.assert_close(before[:, :4], after[:, :4])
    assert not torch.allclose(before[:, 4], after[:, 4])


def test_target_padding_gets_no_attention():
    decoder = make_decoder()
    target = torch.tensor([[5, 6, 7, 0, 0]])

    decoder(target, torch.randn(1, 3, 16), None, decoder.create_target_mask(target))

    for block in decoder.blocks:
        weights = block.self_attention.attention_weights
        assert weights[..., 3:].max() < 1e-6
        torch.testing.assert_close(weights.sum(-1), torch.ones(1, 2, 5))


def test_a_standalone_decoder_lives_on_one_device():
    decoder = make_decoder()

    assert len({tensor.device for tensor in decoder.state_dict().values()}) == 1


def test_a_model_moved_with_to_runs_on_the_new_device():
    decoder = make_decoder().to("meta")
    target = torch.tensor([[5, 6, 7]], device="meta")

    output = decoder(
        target,
        torch.randn(1, 3, 16, device="meta"),
        None,
        decoder.create_target_mask(target),
    )

    assert output.device.type == "meta"
    assert output.shape == (1, 3, 16)


class ScriptedProjection(nn.Module):
    """
    Replaces the projection layer and emits a fixed token per sentence and step.

    Args:
        script (list[list[int]]): Token ids, one row per sentence in the batch.
        vocab_size (int): Size of the last output dimension.
    """

    def __init__(self, script, vocab_size=14):
        super().__init__()
        self.script = torch.tensor(script)
        self.vocab_size = vocab_size
        self.step = 0

    def forward(self, x):
        tokens = self.script[:, self.step : self.step + 1].expand(-1, x.size(1))
        self.step += 1
        return nn.functional.one_hot(tokens, self.vocab_size).float()


def test_generation_uses_the_start_and_end_tokens_of_the_tokenizer(config):
    model = build_transformer(config).eval()
    model.projection = ScriptedProjection([[5, 6, 3, 7, 7]])

    assert model.generate(["a b"], max_len=6).tolist() == [[2, 5, 6, 3]]


def test_a_finished_sentence_stays_finished_while_the_rest_of_the_batch_runs(config):
    model = build_transformer(config).eval()
    model.projection = ScriptedProjection([[3, 5, 5, 5, 5], [6, 6, 3, 6, 6]])

    generated = model.generate(["a b", "c d"], max_len=6)

    assert generated.tolist() == [[2, 3, 0, 0], [2, 6, 6, 3]]


def test_generation_stops_at_max_seq_len(config):
    model = build_transformer(config).eval()

    generated = model.generate(["a b"], max_len=40, end_symbol=-1)

    assert generated.shape == (1, config["max_seq_len"])


def test_target_padding_follows_the_tokenizer(config):
    model = build_transformer(config).eval()
    model.encoder.pad_token_id = 9

    model(["a b"], torch.tensor([[2, 5, 9, 9]]))

    weights = model.decoder.blocks[0].self_attention.attention_weights
    assert weights[..., 2:].max() < 1e-6


def test_a_source_longer_than_max_seq_len_is_truncated(config):
    model = build_transformer(config).eval()

    encoder_output, _ = model.encoder(["a " * 40])

    assert encoder_output.shape == (1, config["max_seq_len"], config["d_model"])


def test_a_model_that_memorised_two_sentences_can_generate_them(config):
    model = build_transformer(config | {"d_model": 32, "d_ff": 64})
    source = ["a b c", "d e f"]
    target = torch.tensor([[2, 7, 8, 9, 10, 3], [2, 11, 5, 3, 0, 0]])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.NLLLoss(ignore_index=0)

    for _ in range(200):
        log_probs = model(source, target[:, :-1])
        loss = criterion(log_probs.flatten(0, 1), target[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert model.eval().generate(source, max_len=8).tolist() == target.tolist()
