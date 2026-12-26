import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from transformer import model, simplified_model
from transformer.model import (
    Decoder,
    Encoder,
    InputEmbedding,
    LayerNorm,
    MultiHeadAttention,
    create_transformer,
)


@pytest.fixture
def model_config(config):
    return config | {"target_vocab_size": 14}


def test_changing_a_later_target_token_does_not_change_earlier_outputs(model_config):
    transformer = create_transformer(model_config).eval()

    before, _, _ = transformer(["a b"], torch.tensor([[2, 5, 6, 7]]))
    after, _, _ = transformer(["a b"], torch.tensor([[2, 5, 6, 8]]))

    torch.testing.assert_close(before[:, :3], after[:, :3])
    assert not torch.allclose(before[:, 3], after[:, 3])


def test_encoder_returns_the_last_layer_weights_when_asked(model_config):
    encoder = create_transformer(model_config).eval().encoder

    _, _, weights = encoder(["a b"], return_last_layer_attn_weights=True)
    _, _, not_requested = encoder(["a b"])

    assert weights.shape == (1, 2, 4, 4)
    assert not_requested is None


def test_the_layer_count_and_length_come_from_the_shared_config(model_config):
    transformer = create_transformer(model_config)

    assert len(transformer.encoder.layers) == model_config["num_layers"]
    assert len(transformer.decoder.blocks) == model_config["num_layers"]
    assert transformer.encoder.positional_encoding.max_len == model_config["max_seq_len"]


def test_a_requested_device_is_respected(model_config):
    transformer = create_transformer(model_config | {"device": torch.device("meta")})

    assert {p.device.type for p in transformer.parameters()} == {"meta"}


@pytest.mark.parametrize("part", [Encoder, Decoder])
def test_a_standalone_part_lives_on_the_requested_device(part, model_config):
    settings = model_config | {"max_len_pe": 16, "device": torch.device("meta")}

    built = part.from_config(settings, n_layers=1)

    assert {tensor.device.type for tensor in built.state_dict().values()} == {"meta"}


def test_a_model_moved_with_to_runs_on_the_new_device(model_config):
    transformer = create_transformer(model_config).to("meta")

    output, _, _ = transformer(["a b"], torch.tensor([[2, 5, 6]], device="meta"))

    assert output.device.type == "meta"
    assert output.shape == (1, 3, 14)


def test_an_added_pad_token_has_its_own_embedding(tmp_path):
    tokenizer = Tokenizer(
        models.WordLevel({"a": 0, "b": 1, "[UNK]": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(
        tmp_path
    )

    embeddings, padding_mask = InputEmbedding(8, str(tmp_path))(["a b a", "a"])

    assert embeddings.shape == (2, 3, 8)
    assert padding_mask[1, 0, 0].tolist() == [False, True, True]


@pytest.mark.parametrize("implementation", ["model", "simplified_model"])
def test_attention_matches_pytorch(implementation):
    query, key, value = (torch.randn(2, 4, 5, 8) for _ in range(3))
    keep = torch.ones(5, 5, dtype=torch.bool).tril()[None, None]

    if implementation == "model":
        output, _ = MultiHeadAttention.scaled_dot_product_attention(
            query, key, value, dropout=None, mask=~keep
        )
    else:
        output, _ = simplified_model.MultiHeadAttentionBlock.attention(
            query, key, value, mask=keep, dropout=None
        )

    expected = F.scaled_dot_product_attention(query, key, value, attn_mask=keep)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("implementation", ["model", "simplified_model"])
def test_multi_head_attention_matches_pytorch_with_copied_weights(implementation):
    if implementation == "model":
        ours = MultiHeadAttention(num_heads=4, d_model=16, dropout=0.0)
        projections = [ours.W_q, ours.W_k, ours.W_v, ours.W_o]
    else:
        ours = simplified_model.MultiHeadAttentionBlock(d_model=16, h=4, dropout=0.0)
        projections = [ours.w_q, ours.w_k, ours.w_v, ours.w_o]
    has_bias = projections[0].bias is not None
    reference = nn.MultiheadAttention(16, 4, bias=has_bias, batch_first=True)
    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.cat([p.weight for p in projections[:3]]))
        reference.out_proj.weight.copy_(projections[3].weight)
        if has_bias:
            reference.in_proj_bias.copy_(torch.cat([p.bias for p in projections[:3]]))
            reference.out_proj.bias.copy_(projections[3].bias)
    query, memory = torch.randn(2, 5, 16), torch.randn(2, 7, 16)

    output = ours(query, memory, memory)

    output = output[0] if isinstance(output, tuple) else output
    torch.testing.assert_close(output, reference(query, memory, memory)[0])


@pytest.mark.parametrize("implementation", ["model", "simplified_model"])
def test_positional_encoding_matches_the_paper(implementation):
    if implementation == "model":
        encoding = model.PositionalEncoding(d_model=16, dropout=0.0, max_len=20)
    else:
        encoding = simplified_model.PositionalEncoding(16, 20, dropout=0.0)

    for position in range(20):
        for i in range(8):
            angle = torch.tensor(position / 10000 ** (2 * i / 16))
            torch.testing.assert_close(encoding.pe[0, position, 2 * i], angle.sin())
            torch.testing.assert_close(encoding.pe[0, position, 2 * i + 1], angle.cos())


def test_layer_norm_matches_pytorch():
    x = torch.randn(2, 5, 16)

    torch.testing.assert_close(LayerNorm(16)(x), nn.LayerNorm(16, eps=1e-5)(x))
