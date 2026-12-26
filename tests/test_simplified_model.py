import torch

from transformer.simplified_model import Decoder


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
