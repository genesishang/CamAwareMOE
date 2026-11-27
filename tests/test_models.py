import pytest
import torch
from torch import nn
from torchvision.models import get_model

from camawaremoe.classes import imagenet_indices
from camawaremoe.models import build_model, register
from camawaremoe.models.heads import swap_head


@pytest.mark.parametrize("arch, head", [("resnet18", "fc"), ("mobilenet_v3_small", "classifier.3")])
def test_imagenet_rows_head_keeps_the_imagenet_predictions(arch, head):
    """Before training, the 200-class model equals the ImageNet model restricted to our classes."""
    torch.manual_seed(0)
    model = get_model(arch, weights=None).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = model(x)[:, imagenet_indices()]
        assert swap_head(model) == head
        assert torch.allclose(model(x), expected, atol=1e-5)


def test_build_model_records_its_head():
    model = build_model({"name": "resnet18", "pretrained": None, "head": "random"})
    assert model.head_name == "fc"
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 200)


def test_registered_builder_wins():
    @register("tiny_test_model")
    def build(cfg):
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 200))

    assert isinstance(build_model({"name": "tiny_test_model"}), nn.Sequential)


def test_unknown_model_and_missing_head_are_errors():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model({"name": "not_a_model"})
    with pytest.raises(ValueError, match="no 1000-way"):
        swap_head(nn.Linear(4, 5))
