import pytest
import torch

from transformer import visualization
from transformer.simplified_model import build_transformer


@pytest.fixture
def small_model(config):
    return build_transformer(config).eval()


def test_attention_plot_shows_the_weights_of_the_model(small_model):
    figure = visualization.plot_attention_patterns(small_model, "a b c")

    plotted = torch.tensor(figure.axes[0].collections[0].get_array().data).reshape(5, 5)
    weights = small_model.encoder.blocks[-1].self_attention.attention_weights
    torch.testing.assert_close(plotted, weights[0, 0], check_dtype=False)


def test_running_it_twice_works(small_model, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(visualization, "build_transformer", lambda config: small_model)
    monkeypatch.setattr(visualization, "get_device_config", lambda: "cpu")

    visualization.main()
    visualization.main()

    saved = {path.name for path in tmp_path.rglob("*.png")}
    assert saved == {"attention_patterns.png", "positional_encoding.png"}
