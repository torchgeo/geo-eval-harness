"""Numerical, training, and caching contracts for dense segmentation probes."""

import math
from typing import Literal
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import PatchEmbed
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.functional.classification import (
    multiclass_confusion_matrix,
    multiclass_f1_score,
    multiclass_jaccard_index,
    multiclass_precision,
    multiclass_recall,
)
from torchvision.models.swin_transformer import SwinTransformer

from geo_eval_harness.boundary_iou import MulticlassBoundaryIoU
from geo_eval_harness.config.schema import SegmentationConfig, SegmentationLBFGSConfig
from geo_eval_harness.results import bootstrap_miou, per_class_iou
from geo_eval_harness.segmentation_features import FrozenSegmentationFeatures
from geo_eval_harness.segmentation_probe import (
    CachedFeaturesDataset,
    GPUTensorCache,
    SegmentationProbe,
    _resolve_num_prefix_tokens,
)
from geo_eval_harness.segmentation_task import (
    EpochRecord,
    SegmentationSolver,
    _EpochTracker,
    build_seg_probe_and_solver,
)
from tests.support.numerical import isolated_torch_rng as isolated_torch_rng

NUM_CLASSES = 5

pytestmark = pytest.mark.usefixtures("isolated_torch_rng")

_VIT_LAYERS = ["blocks.3", "blocks.2", "blocks.1", "blocks.0"]


def test_bootstrap_miou_uses_per_image_resampling() -> None:
    """Bootstrap intervals reflect variation across held-out images."""
    confusions = torch.tensor([[[0, 4], [0, 0]], [[0, 0], [0, 4]]])

    lower, upper = bootstrap_miou(confusions, n_boot=200, seed=7)

    assert (lower, upper) == pytest.approx((0.0, 1.0))
    # The mixed-image draw has mIoU 0.25, not the mean of the per-image scores (0.5).
    central = bootstrap_miou(confusions, n_boot=200, ci=10, seed=7)
    assert central == pytest.approx((0.25, 0.25))


@pytest.mark.parametrize("shape", [(2, 2), (0, 2, 2), (3, 2, 3)])
def test_bootstrap_miou_rejects_invalid_confusions(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"shape|square"):
        bootstrap_miou(torch.zeros(shape))


def test_bootstrap_miou_can_be_disabled() -> None:
    assert all(np.isnan(value) for value in bootstrap_miou(torch.zeros(2, 2, 2), n_boot=0))


class MockBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(3, 16, kernel_size=3, padding=1, stride=2), nn.ReLU())
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=2), nn.ReLU()
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x


class WrappedBackbone(nn.Module):
    """Match BenchModel wrappers, which nest layers under ``backbone``."""

    def __init__(self):
        super().__init__()
        self.backbone = MockBackbone()

    def forward(self, x):
        return self.backbone(x)


class ViTBackbone(nn.Module):
    """Expose token-first ``(B, L, C)`` features to the hooks."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 16, kernel_size=16, stride=16)
        self.blocks = nn.Identity()

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.blocks(x)
        return x


class TwoChannelBackbone(nn.Module):
    num_channels = 2

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 8, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(x).mean(dim=(-2, -1))


@pytest.fixture
def mock_backbone():
    return MockBackbone()


@pytest.fixture
def dummy_data():
    images = torch.randn(2, 3, 64, 64)
    masks = torch.randint(0, NUM_CLASSES, (2, 64, 64))
    return {"image": images, "mask": masks}


def make_probe(backbone, layers, head_type="linear", *, freeze=True, hidden_dim=None):
    return SegmentationProbe(
        backbone=backbone,
        layer_names=layers,
        num_classes=NUM_CLASSES,
        freeze_backbone=freeze,
        head_type=head_type,
        hidden_dim=hidden_dim,
    )


def make_loader(images, masks, *, as_dict=False, mask_4d=False):
    if mask_4d:
        masks = masks.unsqueeze(1)
    if as_dict:

        class DictDataset(torch.utils.data.Dataset):
            def __len__(self):
                return len(images)

            def __getitem__(self, idx):
                return {"image": images[idx], "mask": masks[idx]}

        return DataLoader(DictDataset(), batch_size=2)
    return DataLoader(TensorDataset(images, masks), batch_size=2)


def test_probe_unknown_head_type(mock_backbone):
    with pytest.raises(ValueError, match="Unknown head_type"):
        SegmentationProbe(
            backbone=mock_backbone, layer_names=["layer1"], num_classes=2, head_type="invalid_type"
        )


def test_probe_rejects_missing_or_duplicate_layers(mock_backbone):
    """Reject invalid hook layers before feature extraction."""
    with pytest.raises(ValueError, match="not found"):
        SegmentationProbe(
            backbone=mock_backbone,
            layer_names=["not_a_layer"],
            num_classes=NUM_CLASSES,
        )
    with pytest.raises(ValueError, match="must be unique"):
        SegmentationProbe(
            backbone=mock_backbone,
            layer_names=["layer1", "layer1"],
            num_classes=NUM_CLASSES,
        )


def test_build_seg_probe_requires_spatial_layers(mock_backbone):
    """A pooled image vector is not a spatial segmentation feature map."""
    config = SegmentationConfig(layers=[], head="fpn", scheduler="none")
    with pytest.raises(ValueError, match=r"requires segmentation\.layers"):
        build_seg_probe_and_solver(
            mock_backbone,
            num_classes=NUM_CLASSES,
            config=config,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize("fuse", [False, True])
def test_frozen_features_selects_taps_without_a_dry_run(*, fuse: bool) -> None:
    model = WrappedBackbone()
    images = torch.randn(2, 3, 10, 14, requires_grad=True)
    with torch.no_grad():
        first = model.backbone.layer1(images)
        expected = [first, model.backbone.layer2(first)] if fuse else [first]
    config = SegmentationConfig(
        head="linear_lbfgs",
        layers=["layer1", "layer2"],
        lbfgs=SegmentationLBFGSConfig(fuse_layers=fuse),
    )
    with (
        mock.patch.object(model, "forward", wraps=model.forward) as forward,
        FrozenSegmentationFeatures(model, config) as extract,
    ):
        forward.assert_not_called()
        model.train()
        features, fractions = extract(images)
        forward.assert_called_once()
        assert not model.training
        assert not any(parameter.requires_grad for parameter in model.parameters())
        assert not any(feature.requires_grad for feature in features)
        torch.testing.assert_close(features, expected)
        assert fractions == (1.0, 1.0)
    assert not model.backbone.layer1._forward_hooks
    assert not model.backbone.layer2._forward_hooks


@pytest.mark.parametrize("temporal_pool", ["mean", "max"])
def test_frozen_features_prefers_dense_and_pools_time(
    temporal_pool: Literal["mean", "max"],
) -> None:
    class DenseModel(nn.Module):
        supports_spatial_features = True

        def forward_spatial_features(
            self, images: torch.Tensor
        ) -> tuple[torch.Tensor, tuple[float, float]]:
            return images[:, :1], (0.75, 0.5)

    images = torch.arange(24, dtype=torch.float32).reshape(2, 3, 1, 2, 2)
    config = SegmentationConfig(layers=["not_a_dense_hook"], temporal_pool=temporal_pool)
    with FrozenSegmentationFeatures(DenseModel(), config) as extract:
        features, fractions = extract(images)
    expected = images.mean(dim=1) if temporal_pool == "mean" else images.amax(dim=1)
    torch.testing.assert_close(features, [expected])
    assert fractions == (0.75, 0.5)
    fused = SegmentationConfig(head="linear_lbfgs", lbfgs=SegmentationLBFGSConfig(fuse_layers=True))
    with pytest.raises(ValueError, match="requires at least two hook layers"):
        FrozenSegmentationFeatures(DenseModel(), fused)


def test_frozen_features_rejects_unaligned_fusion() -> None:
    class PackedBackbone(MockBackbone):
        supports_spatial_layer_fusion = False

    config = SegmentationConfig(
        head="linear_lbfgs",
        layers=["layer1", "layer2"],
        lbfgs=SegmentationLBFGSConfig(fuse_layers=True),
    )
    with pytest.raises(ValueError, match="intermediate tokens are not aligned"):
        FrozenSegmentationFeatures(PackedBackbone(), config)


def test_frozen_features_rejects_invalid_dense_fractions() -> None:
    class InvalidDenseModel(nn.Module):
        supports_spatial_features = True

        def forward_spatial_features(
            self, images: torch.Tensor
        ) -> tuple[torch.Tensor, tuple[float, float]]:
            return images, (1.0, float("nan"))

    with (
        FrozenSegmentationFeatures(InvalidDenseModel(), SegmentationConfig()) as extract,
        pytest.raises(ValueError, match="valid H/W fractions"),
    ):
        extract(torch.rand(1, 3, 8, 8))


def test_frozen_features_drops_distillation_prefix_tokens() -> None:
    class DistilledTokens(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_token = nn.Parameter(torch.full((1, 1, 2), -1.0))
            self.dist_token = nn.Parameter(torch.full((1, 1, 2), -2.0))
            self.block = nn.Identity()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            patches = images.flatten(2).transpose(1, 2)
            return self.block(torch.cat([self.cls_token, self.dist_token, patches], dim=1))

    images = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 3)
    with FrozenSegmentationFeatures(
        DistilledTokens(), SegmentationConfig(layers=["block"])
    ) as extract:
        features, fractions = extract(images)
    torch.testing.assert_close(features, [images])
    assert fractions == (1.0, 1.0)


def test_frozen_features_reorders_torchvision_swin_stage() -> None:
    model = SwinTransformer(
        patch_size=[2, 2], embed_dim=8, depths=[1, 1], num_heads=[1, 2], window_size=[2, 2]
    ).eval()
    images = torch.randn(1, 3, 12, 20)
    with torch.no_grad():
        expected = model.features[:2](images).permute(0, 3, 1, 2)
    with FrozenSegmentationFeatures(model, SegmentationConfig(layers=["features.1"])) as extract:
        features, _ = extract(images)
    torch.testing.assert_close(features, [expected])


def test_frozen_features_accepts_timm_channels_last_format() -> None:
    embed = PatchEmbed(img_size=12, patch_size=2, embed_dim=8, output_fmt="NHWC")
    model = nn.Sequential(embed)
    images = torch.randn(1, 3, 12, 12)
    with torch.no_grad():
        expected = embed(images).permute(0, 3, 1, 2)
    with FrozenSegmentationFeatures(model, SegmentationConfig(layers=["0"])) as extract:
        features, _ = extract(images)
    torch.testing.assert_close(features, [expected])


def test_frozen_features_rejects_pooled_hooks_and_cleans_up() -> None:
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    with (
        pytest.raises(ValueError, match="not a pooled embedding"),
        FrozenSegmentationFeatures(model, SegmentationConfig(layers=["1"])) as extract,
    ):
        extract(torch.rand(1, 3, 8, 8))
    assert not model[1]._forward_hooks


def test_build_seg_solver_uses_criterion_ignore_index(mock_backbone):
    """Metrics inherit the loss ignore_index when no separate override is set."""
    config = SegmentationConfig(layers=["layer1"], head="linear", ignore_index=7, scheduler="none")
    _, solver = build_seg_probe_and_solver(
        mock_backbone,
        num_classes=NUM_CLASSES,
        config=config,
        device=torch.device("cpu"),
    )
    assert solver.ignore_index == 7


@pytest.mark.parametrize("ignore_index", [0, NUM_CLASSES - 1])
def test_build_seg_solver_rejects_ignore_index_that_is_a_class_id(
    mock_backbone, ignore_index: int
) -> None:
    config = SegmentationConfig(layers=["layer1"], head="linear", ignore_index=ignore_index)
    with pytest.raises(ValueError, match="ignore_index"):
        build_seg_probe_and_solver(
            mock_backbone,
            num_classes=NUM_CLASSES,
            config=config,
            device=torch.device("cpu"),
        )


def test_probe_dry_run_exception_handling():
    """Backbone failures during shape inference must remain visible."""

    class BrokenBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            # A valid hook layer lets construction reach the failing forward pass.
            self.layer1 = nn.Conv2d(3, 4, 1)

        def forward(self, x):
            del x
            raise RuntimeError("Backbone crash")

    backbone = BrokenBackbone()

    with pytest.raises(RuntimeError):
        SegmentationProbe(backbone, ["layer1"], 2)


def test_segmentation_probe_initialization(mock_backbone, dummy_data):
    """Freeze backbone parameters while leaving the probe head trainable."""
    images = dummy_data["image"]
    num_classes = 5
    layer_names = ["layer1", "layer2"]

    probe = SegmentationProbe(
        backbone=mock_backbone,
        layer_names=layer_names,
        num_classes=num_classes,
        freeze_backbone=True,
        head_type="linear",
    )

    logits = probe(images)
    assert logits.shape == (2, num_classes, 64, 64)

    for param in probe.backbone.parameters():
        assert param.requires_grad is False

    for param in probe.head.parameters():
        assert param.requires_grad is True


def test_segmentation_probe_conv_block_head(mock_backbone, dummy_data):
    data = dummy_data
    num_classes = 5

    probe = SegmentationProbe(
        backbone=mock_backbone,
        layer_names=["layer2"],
        num_classes=num_classes,
        head_type="conv_block",
        hidden_dim=16,
    )

    logits = probe(data["image"])
    assert logits.shape == (2, num_classes, 64, 64)
    from geo_eval_harness.models.segmentation_heads import ConvBlockHead

    assert isinstance(probe.head, ConvBlockHead)


def test_solver_fit_and_evaluate(mock_backbone, dummy_data):
    data = dummy_data
    dataset = TensorDataset(data["image"], data["mask"])
    loader = DataLoader(dataset, batch_size=2)

    probe = SegmentationProbe(
        backbone=mock_backbone, layer_names=["layer1", "layer2"], num_classes=NUM_CLASSES
    )

    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu")
    assert [group["lr"] for group in solver.optimizer.param_groups] == [1e-3]

    solver.fit(loader, epochs=1, verbose=True)

    metrics = solver.evaluate(loader)

    assert isinstance(metrics, dict)
    assert metrics.keys() == {
        "mIoU",
        "fw_IoU",
        "precision",
        "recall",
        "f1",
        "boundary_IoU",
        "boundary_IoU_width",
        "loss",
    }
    assert 0.0 <= metrics["mIoU"] <= 1.0
    assert 0.0 <= metrics["boundary_IoU"] <= 1.0
    assert metrics["boundary_IoU_width"] >= 1.0
    assert math.isfinite(metrics["loss"])
    assert metrics["loss"] > 0


@pytest.mark.parametrize("collect_confusions", [False, True])
@pytest.mark.parametrize(
    ("as_dict", "mask_4d", "ignore_index"), [(False, False, 255), (True, True, -1)]
)
def test_solver_evaluation_parity(
    *,
    collect_confusions: bool,
    as_dict: bool,
    mask_4d: bool,
    ignore_index: int,
) -> None:
    """Both paths reset metrics and preserve optional outputs in sample order."""
    predictions = torch.tensor(
        [
            [[0, 1, 2], [2, 1, 0]],
            [[2, 2, 1], [0, 0, 1]],
            [[1, 0, 1], [2, 2, 0]],
            [[0, 2, 2], [1, 1, 0]],
            [[2, 1, 0], [0, 2, 1]],
        ]
    )
    masks = torch.tensor(
        [
            [[0, 1, 2], [1, 255, 0]],
            [[2, 0, 1], [0, 1, 255]],
            [[255, 0, 1], [2, 0, 0]],
            [[2, 2, 1], [1, 0, 0]],
            [[255, 255, 255], [255, 255, 255]],
        ]
    )
    masks[masks == 255] = ignore_index
    images = nn.functional.one_hot(predictions, num_classes=3).permute(0, 3, 1, 2).float()
    backbone = nn.Sequential(nn.Conv2d(3, 3, 1, bias=False))
    probe = SegmentationProbe(backbone, ["0"], num_classes=3)
    for module in probe.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.dirac_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    solver = SegmentationSolver(probe, num_classes=3, device="cpu", ignore_index=ignore_index)
    loader = make_loader(images, masks, as_dict=as_dict, mask_4d=mask_4d)
    cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)

    solver.evaluate(make_loader(images, predictions))
    probe.train()
    raw_result = solver.evaluate(loader, collect_confusions=collect_confusions)
    assert not probe.training
    assert not probe.backbone.training

    with mock.patch.object(
        backbone,
        "forward",
        side_effect=AssertionError("Cached evaluation must bypass the backbone"),
    ):
        solver.evaluate_cached(
            CachedFeaturesDataset(cache.layer_tensors, predictions), batch_size=3
        )
        probe.train()
        cached_result = solver.evaluate_cached(
            cache, batch_size=3, collect_confusions=collect_confusions
        )
    assert not probe.training
    assert not probe.backbone.training

    metric_args = {"num_classes": 3, "ignore_index": ignore_index}
    expected_metrics = {
        "mIoU": multiclass_jaccard_index(predictions, masks, average="macro", **metric_args).item(),
        "fw_IoU": multiclass_jaccard_index(
            predictions, masks, average="weighted", **metric_args
        ).item(),
        "precision": multiclass_precision(
            predictions, masks, average="macro", **metric_args
        ).item(),
        "recall": multiclass_recall(predictions, masks, average="macro", **metric_args).item(),
        "f1": multiclass_f1_score(predictions, masks, average="macro", **metric_args).item(),
    }
    boundary = MulticlassBoundaryIoU(**metric_args)
    boundary.update(predictions, masks)
    expected_metrics.update(
        boundary_IoU=boundary.compute().item(), boundary_IoU_width=boundary.boundary_width
    )
    if collect_confusions:
        expected_confusions = torch.stack(
            [
                multiclass_confusion_matrix(pred, mask, **metric_args)
                for pred, mask in zip(predictions, masks, strict=True)
            ]
        )
    raw_loss, cached_loss = (
        (result[0] if isinstance(result, tuple) else result)["loss"]
        for result in (raw_result, cached_result)
    )
    assert math.isfinite(raw_loss)
    assert raw_loss == pytest.approx(cached_loss)
    for result in (raw_result, cached_result):
        if collect_confusions:
            assert isinstance(result, tuple)
            metrics, confusions = result
            torch.testing.assert_close(confusions, expected_confusions)
        else:
            metrics = result
        assert isinstance(metrics, dict)
        metrics.pop("loss")
        assert metrics == pytest.approx(expected_metrics)


def test_per_class_iou_scores_absent_classes() -> None:
    # Label rows, prediction columns: class 2 is predicted but unlabeled, class 3 is absent.
    confusion = torch.tensor([[2, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    expected = torch.tensor([0.5, 0.5, 0.0, math.nan], dtype=torch.float64)
    torch.testing.assert_close(per_class_iou(confusion), expected, equal_nan=True)


@pytest.mark.parametrize("class_weight", [None, torch.tensor([0.5, 2.0, 1.0])])
def test_validation_loss_is_the_split_mean_of_the_criterion(
    class_weight: torch.Tensor | None,
) -> None:
    """Uneven and fully ignored batches combine into one criterion mean over the split."""
    torch.manual_seed(0)
    images = torch.randn(5, 3, 4, 4)
    masks = torch.randint(0, 3, (5, 4, 4))
    masks[1, :2] = 255
    masks[4] = 255
    probe = SegmentationProbe(nn.Sequential(nn.Conv2d(3, 3, 1)), ["0"], num_classes=3)
    criterion = nn.CrossEntropyLoss(weight=class_weight, ignore_index=255)
    solver = SegmentationSolver(probe, num_classes=3, device="cpu", criterion=criterion)

    metrics = solver.evaluate(DataLoader(TensorDataset(images, masks), batch_size=2))

    probe.eval()
    with torch.no_grad():
        expected = criterion(probe(images).float(), masks)
    assert isinstance(metrics, dict)
    assert metrics["loss"] == pytest.approx(expected.item(), rel=1e-5)


def test_probe_fpn_head(mock_backbone, dummy_data):
    from geo_eval_harness.models.segmentation_heads import FPNHead

    probe = make_probe(mock_backbone, ["layer2", "layer1"], head_type="fpn", hidden_dim=16)

    assert isinstance(probe.head, FPNHead)

    logits = probe(dummy_data["image"])
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


def test_probe_backbone_prefix_stripping(dummy_data):
    """Unprefixed layer names must resolve inside a BenchModel-style wrapper."""
    backbone = WrappedBackbone()
    probe = make_probe(backbone, ["layer1", "layer2"])
    logits = probe(dummy_data["image"])
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


def test_linear_head_weights_each_scale_before_fusion() -> None:
    from geo_eval_harness.models.segmentation_heads import LinearHead

    head = LinearHead([1, 1], num_classes=1).eval()
    with torch.no_grad():
        head.scale_weights.copy_(torch.tensor([2.0, -0.5]))
        for branch in head.heads:
            branch[0].weight.fill_((1 + branch[0].eps) ** 0.5)
            branch[1].weight.fill_(1)
            branch[1].bias.zero_()
    features = [torch.full((1, 1, 2, 2), 3.0), torch.full((1, 1, 4, 4), 4.0)]
    logits = head(features, 8, 8)
    torch.testing.assert_close(logits, torch.full((1, 1, 8, 8), 4.0))
    logits.sum().backward()
    torch.testing.assert_close(head.scale_weights.grad, torch.tensor([192.0, 256.0]))


def test_probe_conv_block_multi_layer(mock_backbone, dummy_data):
    """Feature maps at different resolutions must align before concatenation."""
    probe = make_probe(mock_backbone, ["layer1", "layer2"], head_type="conv_block", hidden_dim=16)
    logits = probe(dummy_data["image"])
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


def test_probe_unfrozen_backbone(mock_backbone, dummy_data):
    probe = make_probe(mock_backbone, ["layer1"], freeze=False)
    for param in probe.backbone.parameters():
        assert param.requires_grad is True
    logits = probe(dummy_data["image"])
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


def test_probe_vit_token_features():
    """Turn ViT tokens into spatial feature maps before applying the segmentation head."""
    backbone = ViTBackbone()
    probe = make_probe(backbone, ["blocks"], head_type="linear")
    images = torch.randn(2, 3, 64, 64)
    logits = probe(images)
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


def test_probe_uses_backbone_declared_token_grid():
    """Map multi-modality token sequences through the backbone's own layout, not a square guess."""

    class TwoModalityViT(ViTBackbone):
        def forward(self, x):
            tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
            return self.blocks(torch.cat([tokens, 3 * tokens], dim=1))

        def tokens_to_grid(self, tokens):
            first, second = tokens.chunk(2, dim=1)
            side = math.isqrt(first.shape[1])
            return ((first + second) / 2).transpose(1, 2).reshape(len(tokens), -1, side, side)

    backbone = TwoModalityViT()
    probe = make_probe(backbone, ["blocks"], head_type="linear")
    images = torch.randn(2, 3, 64, 64)

    assert probe(images).shape == (2, NUM_CLASSES, 64, 64)
    expected = 2 * backbone.patch_embed(images)
    torch.testing.assert_close(probe._process_feature(probe._features["blocks"]), expected)


def test_resolve_num_prefix_tokens_walks_module_tree():
    """Read prefix-token counts through wrappers rather than assuming a bare timm model."""

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_prefix_tokens = 5

    class _Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = _Inner()

    assert _resolve_num_prefix_tokens(_Outer()) == 5
    # Non-timm token models declare nothing and must not be guessed at.
    assert _resolve_num_prefix_tokens(nn.Linear(4, 4)) is None


@pytest.mark.parametrize(
    ("prefix", "side", "width"), [(5, 16, 1024), (1, 14, 768)], ids=["dinov3-registers", "vit-cls"]
)
def test_process_feature_preserves_patch_order_after_prefix_removal(
    prefix: int, side: int, width: int
) -> None:
    class TokenBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_prefix_tokens = prefix
            self.blocks = nn.Identity()

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.blocks(torch.zeros(images.shape[0], prefix + side**2, width))

    probe = make_probe(TokenBackbone(), ["blocks"], head_type="linear")
    assert probe.channels_list == [width]
    assert probe.feature_hw_list == [(side, side)]
    tokens = torch.arange(2 * (prefix + side**2) * width).reshape(2, prefix + side**2, width)
    features = probe._process_feature(tokens)
    torch.testing.assert_close(
        features.flatten(2).transpose(1, 2), tokens[:, prefix:], rtol=0, atol=0
    )


def test_process_feature_rejects_unreshapeable_tokens():
    """Prefix metadata fixes the token axis; reject non-square token counts."""

    class _OddBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_prefix_tokens = 2  # 261 - 2 = 259, not a square
            self.blocks = nn.Identity()

        def forward(self, x):
            b = x.shape[0]
            return self.blocks(torch.randn(b, 261, 1024))

    with pytest.raises(ValueError, match="Could not reshape 3D feature map"):
        make_probe(_OddBackbone(), ["blocks"], head_type="linear")


def test_probe_dry_run_uses_backbone_num_channels():
    """Dry-run channel inference supports non-RGB benchmark models."""
    backbone = TwoChannelBackbone()
    probe = make_probe(backbone, [], head_type="linear")
    images = torch.randn(2, 2, 64, 64)
    logits = probe(images)
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


class _ChannelsLastBackbone(nn.Module):
    """Emit an NHWC stage map whose grid is wider than its channels (Swin stage 0 at 512)."""

    def __init__(self, feature_layout: str | None) -> None:
        super().__init__()
        from torchvision.ops.misc import Permute

        self.feature_layout = feature_layout
        self.stage = nn.Sequential(nn.Conv2d(3, 8, kernel_size=4, stride=4), Permute([0, 2, 3, 1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage(x)


def test_probe_reads_declared_nhwc_maps_whose_grid_exceeds_the_channels() -> None:
    probe = make_probe(_ChannelsLastBackbone("nhwc"), ["stage"], head_type="linear")
    assert probe.channels_list == [8]
    assert probe.feature_hw_list == [(56, 56)]
    nhwc = torch.randn(2, 56, 56, 8)
    torch.testing.assert_close(probe._process_feature(nhwc), nhwc.permute(0, 3, 1, 2))
    # Undeclared, the shape guess reads the 56-wide grid as channels.
    assert make_probe(_ChannelsLastBackbone(None), ["stage"]).channels_list == [56]


def test_timm_swin_declares_nhwc_stage_maps() -> None:
    from geo_eval_harness.models.timm import TimmPatchBenchModel
    from tests.support.models import bands

    model = TimmPatchBenchModel(
        bands(3), model_name="swin_tiny_patch4_window7_224", pretrained=False
    )
    probe = make_probe(model, ["layers.3", "layers.0"], head_type="fpn")

    assert model.feature_layout == "nhwc"
    assert probe.channels_list == [768, 96]
    assert probe.feature_hw_list == [(7, 7), (56, 56)]


def test_timm_cnn_declares_no_feature_layout() -> None:
    from geo_eval_harness.models.timm import TimmPatchBenchModel
    from tests.support.models import bands

    model = TimmPatchBenchModel(bands(3), model_name="resnet18", pretrained=False)
    assert model.feature_layout is None


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    ("lr_scheduler", "expected_lrs"),
    [("none", [1e-3, 1e-3, 1e-3]), ("cosine", [1e-3, 0.0005005, 1e-6])],
)
def test_solver_training_schedule_and_frozen_backbone(
    lr_scheduler: str, expected_lrs: list[float], *, cached: bool
) -> None:
    """Both training paths step the scheduler per epoch and only update the head."""
    rng = torch.Generator().manual_seed(3)
    images = torch.randn(2, 3, 8, 8, generator=rng)
    masks = torch.randint(0, NUM_CLASSES, (2, 8, 8), generator=rng)
    masks[0, :2, :2] = 255
    loader = make_loader(images, masks, as_dict=True, mask_4d=True)
    backbone = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
    probe = make_probe(backbone, ["1"])
    solver = SegmentationSolver(
        model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu", lr_scheduler=lr_scheduler
    )
    backbone_before = {name: value.clone() for name, value in backbone.state_dict().items()}
    head_before = [param.detach().clone() for param in probe.head.parameters()]
    lrs = []

    def record_lr(_module: nn.Module, _inputs: tuple[object, ...]) -> None:
        lrs.append(solver.optimizer.param_groups[0]["lr"])

    hook = probe.head.register_forward_pre_hook(record_lr)
    if cached:
        cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
        result = solver.fit_cached(cache, batch_size=2, epochs=2, verbose=False)
    else:
        result = solver.fit(loader, epochs=2, verbose=False)
    hook.remove()

    assert result is None
    assert solver.val_history == []
    assert solver.best_epoch is None
    assert solver.best_val_score is None
    assert [*lrs, solver.optimizer.param_groups[0]["lr"]] == pytest.approx(expected_lrs)
    assert not backbone.training
    for name, value in backbone.state_dict().items():
        torch.testing.assert_close(value, backbone_before[name], rtol=0, atol=0)
    assert all(param.grad is None for param in backbone.parameters())
    assert any(
        not torch.equal(before, after)
        for before, after in zip(head_before, probe.head.parameters(), strict=True)
    )


def test_solver_fit_with_val_loader(mock_backbone, dummy_data):
    """A single completed epoch is the selected validation epoch."""
    images, masks = dummy_data["image"], dummy_data["mask"]
    train_loader = make_loader(images, masks)
    val_loader = make_loader(images, masks)
    probe = make_probe(mock_backbone, ["layer1"])
    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu")
    val_miou = solver.fit(train_loader, val_loader=val_loader, epochs=1, verbose=False)
    assert isinstance(val_miou, float)
    assert 0.0 <= val_miou <= 1.0
    assert solver.val_history == [val_miou]
    assert solver.best_epoch == 1
    assert solver.best_val_score == val_miou


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    ("patience", "epochs_run"),
    [(None, 6), (2, 4), (3, 5), (4, 6)],
)
def test_solver_early_stopping_patience(
    monkeypatch: pytest.MonkeyPatch, patience: int | None, epochs_run: int, *, cached: bool
) -> None:
    scores = [0.3, 0.8, 0.5, 0.8, 0.4, 0.2]  # best at epoch 2; the tie at 4 is not an improvement
    images = torch.randn(2, 3, 8, 8)
    loader = make_loader(images, torch.randint(0, NUM_CLASSES, (2, 8, 8)))
    probe = make_probe(nn.Sequential(nn.Conv2d(3, 4, 1)), ["0"], freeze=cached)
    solver = SegmentationSolver(
        probe, NUM_CLASSES, device="cpu", lr_scheduler="cosine", early_stopping_patience=patience
    )
    calls: list[float] = []

    def validation(*_args: object, **_kwargs: object) -> dict[str, float]:
        calls.append(scores[len(calls)])
        return {"mIoU": calls[-1]}

    monkeypatch.setattr(solver, "_evaluate", validation)
    if cached:
        cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
        result = solver.fit_cached(cache, cache, epochs=len(scores), verbose=False)
    else:
        result = solver.fit(loader, loader, epochs=len(scores), verbose=False)

    assert len(calls) == epochs_run
    assert result == 0.8
    assert solver.best_epoch == 2


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "scores",
    [[0.3, 0.8, 0.2], [0.8, 0.8, 0.2]],
    ids=["earlier-maximum", "earliest-tie"],
)
def test_solver_restores_best_validation_parameters_and_buffers(
    monkeypatch: pytest.MonkeyPatch, scores: list[float], *, cached: bool
) -> None:
    images = torch.randn(2, 3, 8, 8)
    loader = make_loader(images, torch.randint(0, NUM_CLASSES, (2, 8, 8)))
    backbone = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
    probe = make_probe(backbone, ["1"], freeze=cached)
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu", lr=0.1, lr_scheduler="none")
    frozen = {name: p.clone() for name, p in backbone.named_parameters() if not p.requires_grad}
    cache = (
        probe.extract_segmentation_features(loader, cache_dtype=torch.float32) if cached else None
    )
    states: list[dict[str, torch.Tensor]] = []

    def validation(*_args: object, **_kwargs: object) -> dict[str, float]:
        probe.eval()
        states.append({name: value.clone() for name, value in probe.state_dict().items()})
        return {"mIoU": scores[len(states) - 1]}

    monkeypatch.setattr(solver, "_evaluate", validation)
    if cached:
        assert cache is not None
        result = solver.fit_cached(cache, cache, epochs=len(scores), verbose=False)
    else:
        result = solver.fit(loader, loader, epochs=len(scores), verbose=False)

    assert result == max(scores)
    selected = scores.index(max(scores))
    assert len(states) == len(scores)
    assert solver.val_history == scores
    assert solver.best_epoch == selected + 1
    assert solver.best_val_score == max(scores)
    for name, value in probe.state_dict().items():
        torch.testing.assert_close(value, states[selected][name], rtol=0, atol=0)
    assert any(
        not torch.equal(states[selected][name], states[-1][name])
        for name, _ in probe.head.named_parameters(prefix="head")
    )
    assert any(
        not torch.equal(states[selected][name], states[-1][name])
        for name, _ in probe.head.named_buffers(prefix="head")
    )
    if not cached:
        assert any(
            not torch.equal(states[selected][name], states[-1][name])
            for name, _ in backbone.named_parameters(prefix="backbone")
        )
    for name, p in backbone.named_parameters():
        if name in frozen:
            torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)


def test_solver_snapshot_is_independent_and_excludes_frozen_weights() -> None:
    backbone = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
    backbone.register_buffer("runtime_count", torch.tensor(0), persistent=False)
    probe = make_probe(backbone, ["1"]).double()
    backbone[0].weight.requires_grad_(True)
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu")

    solver._select_epoch(1, 0.8, verbose=False)

    captured = {id(tensor) for tensor, _ in solver._best_state}
    assert all(id(p) in captured for p in probe.head.parameters())
    assert all(id(buffer) in captured for buffer in probe.buffers())
    for parameter in backbone.parameters():
        assert (id(parameter) in captured) == parameter.requires_grad

    with torch.no_grad():
        for tensor, saved in solver._best_state:
            assert saved.device.type == "cpu"
            assert not saved.requires_grad
            assert saved.dtype == tensor.dtype
            assert saved.data_ptr() != tensor.data_ptr()
            torch.testing.assert_close(saved, tensor, rtol=0, atol=0)
            tensor.add_(1)
            assert not torch.equal(saved, tensor)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "with_validation", [True, False], ids=["with-validation", "without-validation"]
)
def test_solver_refit_clears_previous_selection(
    monkeypatch: pytest.MonkeyPatch, *, cached: bool, with_validation: bool
) -> None:
    loader = make_loader(torch.randn(2, 3, 8, 8), torch.zeros(2, 8, 8, dtype=torch.long))
    probe = make_probe(nn.Sequential(nn.Conv2d(3, 4, 1)), ["0"])
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu")
    scores = iter([0.9, 0.8, 0.1])
    monkeypatch.setattr(solver, "_evaluate", lambda *_args, **_kwargs: {"mIoU": next(scores)})
    train_data = (
        probe.extract_segmentation_features(loader, cache_dtype=torch.float32) if cached else loader
    )
    fit = solver.fit_cached if cached else solver.fit

    assert fit(train_data, train_data, epochs=2, verbose=False) == 0.9
    assert solver.val_history == [0.9, 0.8]
    head_before_refit = [p.clone() for p in probe.head.parameters()]

    records: list[EpochRecord] = []
    result = fit(
        train_data,
        train_data if with_validation else None,
        epochs=1,
        verbose=False,
        on_epoch=records.append,
    )

    assert solver.epoch_history == records
    assert [record.epoch for record in records] == [1]
    assert records[0].val_miou == (0.1 if with_validation else None)
    assert records[0].backbone_lr is None
    assert records[0].train_steps == 1
    assert result == (0.1 if with_validation else None)
    assert solver.best_epoch == (1 if with_validation else None)
    assert solver.best_val_score == result
    assert solver.val_history == ([0.1] if with_validation else [])
    assert any(
        not torch.equal(before, after)
        for before, after in zip(head_before_refit, probe.head.parameters(), strict=True)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_solver_records_peak_cuda_memory_per_epoch() -> None:
    loader = make_loader(torch.randn(4, 3, 8, 8), torch.zeros(4, 8, 8, dtype=torch.long))
    probe = make_probe(nn.Sequential(nn.Conv2d(3, 4, 1)), ["0"])
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cuda:0")

    solver.fit(loader, loader, epochs=2, verbose=False)

    assert [record.epoch for record in solver.epoch_history] == [1, 2]
    for record in solver.epoch_history:
        assert record.peak_gpu_mem_mb is not None
        assert record.peak_gpu_mem_mb > 0
        assert math.isfinite(record.train_loss)
        assert record.train_miou is not None
        assert 0.0 <= record.train_miou <= 1.0
        assert record.val_loss is not None
        assert math.isfinite(record.val_loss)


def test_epoch_tracker_train_miou_matches_torchmetrics() -> None:
    generator = torch.Generator().manual_seed(0)
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    tracker = _EpochTracker(1, optimizer, "cpu", NUM_CLASSES, ignore_index=255)
    all_logits, all_masks = [], []
    for _ in range(3):
        logits = torch.randn(2, NUM_CLASSES, 6, 6, generator=generator)
        # Class 4 never occurs, so it must be left out of the macro mean, as in validation.
        masks = torch.randint(0, NUM_CLASSES - 1, (2, 6, 6), generator=generator)
        masks[:, 0] = 255
        logits[:, 4] = -100.0
        tracker.add_step(torch.tensor(1.0), 2, logits, masks)
        all_logits.append(logits)
        all_masks.append(masks)

    expected = multiclass_jaccard_index(
        torch.cat(all_logits), torch.cat(all_masks), NUM_CLASSES, average="macro", ignore_index=255
    )
    assert tracker.train_miou() == pytest.approx(expected.item(), abs=1e-6)


@pytest.mark.parametrize("cached", [False, True])
def test_solver_rejects_empty_validation_before_training(*, cached: bool) -> None:
    loader = make_loader(torch.randn(2, 3, 8, 8), torch.zeros(2, 8, 8, dtype=torch.long))
    probe = make_probe(nn.Sequential(nn.Conv2d(3, 4, 1)), ["0"])
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu")
    initial_state = {name: tensor.clone() for name, tensor in probe.state_dict().items()}
    if cached:
        train = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
        val = CachedFeaturesDataset([t[:0] for t in train.layer_tensors], train.masks[:0])
        with pytest.raises(ValueError, match="validation cache must contain at least one sample"):
            solver.fit_cached(train, val, epochs=1, verbose=False)
    else:
        val_loader = make_loader(torch.empty(0, 3, 8, 8), torch.empty(0, 8, 8, dtype=torch.long))
        with pytest.raises(ValueError, match="validation loader must contain at least one batch"):
            solver.fit(loader, val_loader, epochs=1, verbose=False)

    assert not solver.optimizer.state
    for name, tensor in probe.state_dict().items():
        torch.testing.assert_close(tensor, initial_state[name], rtol=0, atol=0)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_solver_rejects_nonfinite_validation(
    monkeypatch: pytest.MonkeyPatch, score: float, *, cached: bool
) -> None:
    loader = make_loader(torch.randn(2, 3, 8, 8), torch.zeros(2, 8, 8, dtype=torch.long))
    probe = make_probe(nn.Sequential(nn.Conv2d(3, 4, 1)), ["0"])
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu")
    monkeypatch.setattr(solver, "_compute_metrics", lambda: {"mIoU": score})
    if cached:
        cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
        with pytest.raises(ValueError, match="must be finite"):
            solver.fit_cached(cache, cache, epochs=1, verbose=False)
    else:
        with pytest.raises(ValueError, match="must be finite"):
            solver.fit(loader, loader, epochs=1, verbose=False)


class MockBackbone4Layer(nn.Module):
    """Four feature scales, as required by DPT."""

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1, stride=1), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Conv2d(8, 16, kernel_size=3, padding=1, stride=2), nn.ReLU())
        self.layer3 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, stride=2), nn.ReLU()
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=2), nn.ReLU()
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


def test_probe_dpt_head_forward():
    from geo_eval_harness.models.segmentation_heads import DPTHead

    backbone = MockBackbone4Layer()
    # Coarse-to-fine order (same convention as FPN)
    probe = make_probe(
        backbone,
        layers=["layer4", "layer3", "layer2", "layer1"],
        head_type="dpt",
        hidden_dim=16,
    )

    assert isinstance(probe.head, DPTHead)

    images = torch.randn(2, 3, 64, 64)
    logits = probe(images)
    assert logits.shape == (2, NUM_CLASSES, 64, 64)


def test_probe_dpt_wrong_num_layers():
    backbone = MockBackbone()
    with pytest.raises(ValueError, match="DPTHead requires exactly 4 feature layers"):
        make_probe(backbone, layers=["layer1", "layer2"], head_type="dpt", hidden_dim=16)


def test_probe_upernet_head_decodes_coarse_to_fine_pyramid():
    """The coarsest map, which has the most channels here, must reach the pyramid pooling module."""
    from geo_eval_harness.models.segmentation_heads import UPerNetHead

    probe = make_probe(
        MockBackbone4Layer(),
        layers=["layer4", "layer3", "layer2", "layer1"],
        head_type="upernet",
        hidden_dim=16,
    )

    assert isinstance(probe.head, UPerNetHead)
    assert probe(torch.randn(2, 3, 64, 64)).shape == (2, NUM_CLASSES, 64, 64)


def _upernet_solver_and_data(n_samples: int, batch_size: int):
    loader = DataLoader(
        TensorDataset(
            torch.randn(n_samples, 3, 32, 32),
            torch.randint(0, NUM_CLASSES, (n_samples, 32, 32)),
        ),
        batch_size=batch_size,
    )
    probe = make_probe(
        MockBackbone4Layer(),
        layers=["layer4", "layer3", "layer2", "layer1"],
        head_type="upernet",
        hidden_dim=16,
    )
    return probe, SegmentationSolver(probe, NUM_CLASSES, device="cpu"), loader


def _fit_upernet(solver, probe, loader, batch_size: int, *, cached: bool) -> None:
    if cached:
        cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
        solver.fit_cached(cache, batch_size=batch_size, epochs=2, verbose=False)
    else:
        solver.fit(loader, epochs=2, verbose=False)


@pytest.mark.parametrize("cached", [False, True])
def test_upernet_rejects_a_training_batch_size_below_its_minimum(*, cached: bool) -> None:
    probe, solver, loader = _upernet_solver_and_data(n_samples=4, batch_size=1)
    initial_state = {name: tensor.clone() for name, tensor in probe.state_dict().items()}

    with pytest.raises(ValueError, match="batch size 1 is below the UPerNetHead minimum of 2"):
        _fit_upernet(solver, probe, loader, batch_size=1, cached=cached)

    assert not solver.optimizer.state
    for name, tensor in probe.state_dict().items():
        torch.testing.assert_close(tensor, initial_state[name], rtol=0, atol=0)


@pytest.mark.parametrize("cached", [False, True])
def test_upernet_rejects_an_epoch_without_a_usable_training_batch(*, cached: bool) -> None:
    """A one-sample training split passes the batch-size check but cannot train UPerNet."""
    probe, solver, loader = _upernet_solver_and_data(n_samples=1, batch_size=2)

    with pytest.raises(ValueError, match="epoch 1 had no usable training batch"):
        _fit_upernet(solver, probe, loader, batch_size=2, cached=cached)

    assert not solver.optimizer.state


def test_upernet_head_decodes_same_scale_vit_features():
    from geo_eval_harness.models.segmentation_heads import UPerNetHead

    head = UPerNetHead([32, 32, 32, 32], num_classes=NUM_CLASSES, hidden_dim=16)
    features = [torch.randn(2, 32, 14, 14) for _ in range(4)]

    assert head(features, 224, 224).shape == (2, NUM_CLASSES, 224, 224)


def test_timm_wrapper_trains_through_probe_and_extracts_without_autograd():
    """Unfrozen probes get backbone gradients; frozen feature extraction still yields arrays."""
    from geo_eval_harness.models.timm import TimmPatchBenchModel
    from geo_eval_harness.utils import extract_features
    from tests.support.models import bands

    model = TimmPatchBenchModel(bands(3), model_name="vit_tiny_patch16_224", pretrained=False)
    images = torch.randn(2, 3, 224, 224)
    probe = make_probe(model, ["blocks.11", "blocks.5"], head_type="fpn", freeze=False)

    probe(images).sum().backward()

    assert model.backbone.blocks[0].attn.qkv.weight.grad is not None
    features, _ = extract_features(
        model, [{"image": images, "label": torch.zeros(2)}], "cpu", description=None
    )
    assert features.shape == (2, model.backbone.num_features)


def test_dpt_fusion_layer_shim_matches_reference():
    """These checks protect decoder behavior when transformers changes its private fusion API."""
    from transformers.models.dpt.modeling_dpt import DPTPreActResidualLayer

    from geo_eval_harness.models.segmentation_heads import _dpt_fusion_layer

    layer = _dpt_fusion_layer(16)

    assert isinstance(layer.projection, nn.Conv2d)
    assert layer.projection.kernel_size == (1, 1)

    # Residual blocks must use pre-activation: ReLU, conv, ReLU, conv.
    assert isinstance(layer.residual_layer1, DPTPreActResidualLayer)
    assert isinstance(layer.residual_layer2, DPTPreActResidualLayer)

    # Each fusion stage doubles the spatial size.
    out = layer(torch.randn(1, 16, 7, 7))
    assert out.shape == (1, 16, 14, 14)

    # Resize the skip input to the main input, not the reverse.
    out = layer(torch.randn(1, 16, 7, 7), torch.randn(1, 16, 3, 3))
    assert out.shape == (1, 16, 14, 14)


def test_dpt_head_upsamples_purely_through_fusion_cascade():
    """Four fusion stages must reach 224x224 from 14x14 without relying on the final resize."""
    from geo_eval_harness.models.segmentation_heads import DPTHead

    head = DPTHead([32, 32, 32, 32], num_classes=NUM_CLASSES, hidden_dim=16)
    features = [torch.randn(1, 32, 14, 14) for _ in range(4)]

    projected = [
        conv(norm(f)) for norm, conv, f in zip(head.input_norms, head.convs, features, strict=True)
    ]
    fused = head.ref[0](projected[0])
    for layer, feat in zip(head.ref[1:], projected[1:], strict=True):
        fused = layer(fused, feat)
    assert fused.shape[-2:] == (224, 224)

    logits = head(features, 224, 224)
    assert logits.shape == (1, NUM_CLASSES, 224, 224)


@pytest.mark.parametrize(("grid", "size", "patch"), [(4, 64, 16), (16, 64, 4), (16, 65, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_patch_linear_head_infers_patch_geometry(
    grid: int, size: int, patch: int, dtype: torch.dtype
) -> None:
    from geo_eval_harness.models.segmentation_heads import PatchLinearHead

    head = PatchLinearHead([8], num_classes=3).to(dtype=dtype)
    logits = head([torch.randn(2, 8, grid, grid, dtype=dtype)], size, size)
    assert head.patch_size == patch
    assert all(param.dtype == dtype for param in head.parameters())
    assert logits.dtype == dtype
    assert logits.shape == (2, 3, size, size)
    assert torch.isfinite(logits).all()


def test_patch_linear_head_keeps_parameter_dtype_for_float16_features() -> None:
    from geo_eval_harness.models.segmentation_heads import PatchLinearHead

    head = PatchLinearHead([8], num_classes=3)
    head([torch.zeros(1, 8, 4, 4)], 64, 64)
    params = list(head.parameters())

    logits = head([torch.randn(2, 8, 4, 4).half()], 64, 64)

    assert all(param.dtype == torch.float32 for param in params)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_patch_linear_head_ignores_extra_channels():
    """PatchLinearHead uses only the first feature map when extra layers are passed."""
    from geo_eval_harness.models.segmentation_heads import PatchLinearHead

    head = PatchLinearHead([8, 16], num_classes=3)
    primary = torch.randn(2, 8, 16, 16)
    extra = torch.randn(2, 16, 8, 8)
    expected = head([primary], 64, 64)
    torch.testing.assert_close(head([primary, extra], 64, 64), expected)
    torch.testing.assert_close(head([primary, extra * 100], 64, 64), expected)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("meta", id="meta-device-without-cuda"),
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
    ],
)
def test_probe_patch_linear_head_initializes_on_backbone_device(device: str) -> None:
    from geo_eval_harness.models.segmentation_heads import PatchLinearHead

    probe = make_probe(ViTBackbone().to(device), ["blocks"], head_type="patch_linear")

    assert isinstance(probe.head, PatchLinearHead)
    assert probe.head.conv is not None
    assert probe.head.patch_size == 16
    for param in probe.head.parameters():
        assert param.device == torch.device(device)
        assert param.dtype == torch.get_default_dtype()


def test_probe_patch_linear_head_vit() -> None:
    from geo_eval_harness.models.segmentation_heads import PatchLinearHead

    probe = make_probe(ViTBackbone(), ["blocks"], head_type="patch_linear")
    assert isinstance(probe.head, PatchLinearHead)
    assert probe.head.conv is not None
    params = list(probe.head.parameters())
    optimizer = torch.optim.SGD(params, lr=0.1)
    initial_weight = probe.head.conv.weight.detach().clone()

    images = torch.randn(2, 3, 64, 64)
    logits = probe(images)
    assert logits.shape == (2, NUM_CLASSES, 64, 64)
    logits.square().mean().backward()
    optimizer.step()

    assert all(param.grad is not None for param in params)
    assert [id(param) for param in probe.head.parameters()] == [id(param) for param in params]
    assert not torch.equal(probe.head.conv.weight, initial_weight)


def test_probe_patch_linear_cached_features():
    images = torch.randn(2, 3, 64, 64)
    masks = torch.randint(0, NUM_CLASSES, (2, 64, 64))
    loader = make_loader(images, masks)
    probe = make_probe(ViTBackbone(), ["blocks"], head_type="patch_linear")
    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu")

    train_cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    val_miou = solver.fit_cached(train_cache, val_cache=train_cache, batch_size=2, epochs=1)

    assert isinstance(val_miou, float)
    assert 0.0 <= val_miou <= 1.0


@pytest.mark.parametrize("as_dict", [False, True])
def test_extract_segmentation_features_preserves_layer_values_and_masks(
    mock_backbone, dummy_data, *, as_dict: bool
) -> None:
    images, masks = dummy_data["image"], dummy_data["mask"]
    loader = make_loader(images, masks, as_dict=as_dict)
    probe = make_probe(mock_backbone, ["layer1", "layer2"])

    cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float16)

    assert isinstance(cache, CachedFeaturesDataset)
    assert len(cache) == len(images)
    feats, mask = cache[0]
    assert len(feats) == 2
    assert feats[0].dtype == torch.float16
    assert mask.dtype == torch.int64
    with torch.no_grad():
        first = mock_backbone.layer1(images)
        second = mock_backbone.layer2(first)
    for actual, expected in zip(cache.layer_tensors, [first, second], strict=True):
        torch.testing.assert_close(actual, expected.half())
    torch.testing.assert_close(cache.masks, masks)


def test_solver_fit_cached(mock_backbone, dummy_data):
    images, masks = dummy_data["image"], dummy_data["mask"]
    loader = make_loader(images, masks)
    probe = make_probe(mock_backbone, ["layer1", "layer2"])
    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu")

    train_cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    val_cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)

    val_miou = solver.fit_cached(
        train_cache, val_cache=val_cache, batch_size=2, epochs=1, verbose=False
    )
    assert isinstance(val_miou, float)
    assert solver.val_history == [val_miou]
    assert 0.0 <= val_miou <= 1.0

    metrics = solver.evaluate_cached(val_cache, batch_size=2)
    assert isinstance(metrics, dict)
    assert 0.0 <= metrics["mIoU"] <= 1.0


@pytest.mark.parametrize("fail", [False, True])
def test_extract_segmentation_features_restores_backbone_mode(
    mock_backbone, dummy_data, monkeypatch: pytest.MonkeyPatch, *, fail: bool
) -> None:
    """Feature extraction preserves the caller's backbone train/eval state."""
    images, masks = dummy_data["image"], dummy_data["mask"]
    loader = make_loader(images, masks)
    probe = make_probe(mock_backbone, ["layer1"])
    probe.backbone.train()

    if fail:

        def broken_forward(images: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("feature extraction failed")

        monkeypatch.setattr(mock_backbone, "forward", broken_forward)
        with pytest.raises(RuntimeError, match="feature extraction failed"):
            probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    else:
        probe.extract_segmentation_features(loader, cache_dtype=torch.float32)

    assert probe.backbone.training


def _make_cpu_cache(mock_backbone, dummy_data):
    images, masks = dummy_data["image"], dummy_data["mask"]
    loader = make_loader(images, masks)
    probe = make_probe(mock_backbone, ["layer1", "layer2"])
    return probe.extract_segmentation_features(loader, cache_dtype=torch.float16)


def test_gpu_tensor_cache_from_cached_cpu(mock_backbone, dummy_data, monkeypatch):
    """The device-cache path must also work without CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cache = _make_cpu_cache(mock_backbone, dummy_data)
    gpu_cache = GPUTensorCache.from_cached(cache, device="cpu")

    assert len(gpu_cache) == len(cache)
    assert len(gpu_cache.layer_tensors) == 2
    assert all(tensor.device.type == "cpu" for tensor in gpu_cache.layer_tensors)
    assert gpu_cache.masks.device.type == "cpu"
    assert gpu_cache.layer_tensors[0].dtype == torch.float32  # CPU path uses float32
    assert gpu_cache.masks.dtype == torch.long
    assert gpu_cache.masks.shape == (len(cache), 64, 64)


@pytest.mark.parametrize("amp", [True, False])
def test_host_feature_cache_trains_and_evaluates_without_cuda(
    mock_backbone, dummy_data, monkeypatch: pytest.MonkeyPatch, *, amp: bool
) -> None:
    cache = _make_cpu_cache(mock_backbone, dummy_data)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 8 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

    staged = GPUTensorCache.from_cached(cache, "cuda:0", amp=amp)
    dtype = torch.float16 if amp else torch.float32
    assert staged.device == torch.device("cpu")
    for actual, expected in zip(staged.layer_tensors, cache.layer_tensors, strict=True):
        torch.testing.assert_close(actual, expected.to(dtype=dtype))
    torch.testing.assert_close(staged.masks, cache.masks)

    probe = make_probe(mock_backbone, ["layer1", "layer2"])
    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, device="cpu")
    before = [parameter.detach().clone() for parameter in probe.head.parameters()]
    score = solver.fit_cached(staged, val_cache=staged, batch_size=2, epochs=1, verbose=False)
    assert isinstance(score, float)
    assert 0 <= score <= 1
    assert any(
        not torch.equal(old, new) for old, new in zip(before, probe.head.parameters(), strict=True)
    )
    assert solver.epoch_history[0].train_steps > 0


def test_gpu_tensor_cache_shuffling_keeps_features_paired_with_masks() -> None:
    ids = torch.arange(5).reshape(5, 1, 1)
    cache = CachedFeaturesDataset([ids[:, None].float(), (ids[:, None] + 10).float()], ids)
    gpu_cache = GPUTensorCache.from_cached(cache, device="cpu")

    batches = list(gpu_cache.shuffled_batches(batch_size=2))
    assert [len(masks) for _, masks in batches] == [2, 2, 1]
    observed = torch.cat([masks for _, masks in batches]).flatten()
    torch.testing.assert_close(observed.sort().values, torch.arange(5))
    for features, masks in batches:
        torch.testing.assert_close(features[0][:, 0], masks.float())
        torch.testing.assert_close(features[1][:, 0], masks.float() + 10)


def test_gpu_tensor_cache_ordered_batches(mock_backbone, dummy_data):
    cache = _make_cpu_cache(mock_backbone, dummy_data)
    gpu_cache = GPUTensorCache.from_cached(cache, device="cpu")

    batches = list(gpu_cache.ordered_batches(batch_size=1))
    torch.testing.assert_close(torch.cat([masks for _, masks in batches]), cache.masks)
    for layer, expected in enumerate(cache.layer_tensors):
        actual = torch.cat([features[layer] for features, _ in batches])
        torch.testing.assert_close(actual, expected.float())


def test_solver_fit_cached_reuses_device_caches(mock_backbone, dummy_data):
    """Pre-built caches avoid both backbone calls and repeated device transfers."""
    images, masks = dummy_data["image"], dummy_data["mask"]
    loader = make_loader(images, masks)
    probe = make_probe(mock_backbone, ["layer1", "layer2"])
    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu")

    train_cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    gpu_train = GPUTensorCache.from_cached(train_cache, device="cpu")
    gpu_val = GPUTensorCache.from_cached(train_cache, device="cpu")

    with (
        mock.patch.object(
            mock_backbone,
            "forward",
            side_effect=AssertionError("Cached training must bypass the backbone"),
        ),
        mock.patch.object(
            GPUTensorCache,
            "from_cached",
            side_effect=AssertionError("Pre-built caches must not be transferred again"),
        ),
    ):
        val_miou = solver.fit_cached(
            gpu_train,
            val_cache=gpu_val,
            batch_size=2,
            epochs=1,
            verbose=False,
        )
    assert isinstance(val_miou, float)
    assert 0.0 <= val_miou <= 1.0


def test_solver_fit_cached_builds_missing_validation_gpu_cache(mock_backbone, dummy_data):
    """A supplied training GPU cache must not disable validation caching."""
    images, masks = dummy_data["image"], dummy_data["mask"]
    loader = make_loader(images, masks)
    probe = make_probe(mock_backbone, ["layer1", "layer2"])
    solver = SegmentationSolver(model=probe, num_classes=NUM_CLASSES, lr=1e-3, device="cpu")
    train_cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    val_cache = probe.extract_segmentation_features(loader, cache_dtype=torch.float32)
    gpu_train = GPUTensorCache.from_cached(train_cache, device="cpu")

    with mock.patch.object(
        GPUTensorCache, "from_cached", wraps=GPUTensorCache.from_cached
    ) as transfer:
        val_miou = solver.fit_cached(
            gpu_train,
            val_cache=val_cache,
            batch_size=2,
            epochs=1,
            verbose=False,
        )

    assert isinstance(val_miou, float)
    transfer.assert_called_once_with(val_cache, solver.device, amp=True)


def test_probe_pools_time_series_features(mock_backbone, dummy_data):
    """PASTIS needs every date encoded before temporal pooling to retain seasonal information."""
    probe = SegmentationProbe(mock_backbone, ["layer1", "layer2"], NUM_CLASSES, head_type="fpn")
    images = dummy_data["image"]
    single = probe(images)
    series = probe(images.unsqueeze(1).repeat(1, 3, 1, 1, 1))
    assert series.shape == single.shape
    # Repeating one date must pool back to that date's logits.
    assert torch.allclose(series, single, atol=1e-4)


@pytest.mark.parametrize("temporal_pool", ["mean", "max"])
def test_probe_pools_encoded_dates_with_the_requested_reduction(
    mock_backbone, dummy_data, temporal_pool: str
) -> None:
    images = dummy_data["image"]
    series = torch.stack([images, images * 0.5], dim=1)
    probe = SegmentationProbe(
        mock_backbone, ["layer1"], NUM_CLASSES, head_type="fpn", temporal_pool=temporal_pool
    ).eval()
    with torch.no_grad():
        dates = torch.stack([mock_backbone.layer1(series[:, step]) for step in range(2)], dim=1)
        pooled = dates.mean(dim=1) if temporal_pool == "mean" else dates.amax(dim=1)
        expected = probe.head([pooled], *images.shape[-2:])
        torch.testing.assert_close(probe(series), expected)


def test_probe_rejects_unknown_temporal_pool(mock_backbone):
    with pytest.raises(ValueError, match="temporal_pool"):
        SegmentationProbe(mock_backbone, ["layer1"], NUM_CLASSES, temporal_pool="median")


class FourBlockViT(nn.Module):
    """Four token blocks on one 16-pixel patch grid, like a plain ViT."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, kernel_size=16, stride=16)
        self.blocks = nn.Sequential(*(nn.Linear(8, 8) for _ in range(4)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.patch_embed(x).flatten(2).transpose(1, 2))


@pytest.mark.parametrize("grid", [14, 16, 28])
def test_vit_neck_rescales_one_grid_into_a_stride_pyramid(grid: int) -> None:
    from geo_eval_harness.models.segmentation_heads import ViTNeck

    neck = ViTNeck([8] * 4)
    features = [torch.randn(2, 8, grid, grid) for _ in range(4)]
    shapes = [tuple(f.shape) for f in neck(features)]

    assert shapes == [
        (2, 8, grid // 2, grid // 2),
        (2, 8, grid, grid),
        (2, 8, 2 * grid, 2 * grid),
        (2, 8, 4 * grid, 4 * grid),
    ]
    with pytest.raises(ValueError, match="one channel count"):
        ViTNeck([8, 6, 4, 2])


def test_vit_neck_input_norm_removes_outlier_channel_scale() -> None:
    from geo_eval_harness.models.segmentation_heads import ViTNeck

    features = [torch.randn(2, 8, 14, 14) for _ in range(4)]
    for feature in features:
        feature[:, 0] *= 1e4  # one outlier channel, as in raw ViT block outputs
    plain = ViTNeck([8] * 4, input_norm="none")
    normed = ViTNeck([8] * 4)

    # Max-pool passes the outlier straight through without the norm.
    assert plain(features)[0].abs().max() > 1e3
    # LayerNorm over channels bounds every position: |x| <= sqrt(C - 1) at identity affine.
    assert normed(features)[0].abs().max() <= math.sqrt(7) + 1e-4
    torch.testing.assert_close(normed(features)[1], normed.input_norms[1](features[1]))
    with pytest.raises(ValueError, match="input_norm must be"):
        ViTNeck([8] * 4, input_norm="batchnorm")


@pytest.mark.parametrize("head_type", ["linear", "upernet", "fpn", "unet"])
@pytest.mark.parametrize("cached", [False, True])
def test_probe_vit_neck_trains_with_the_head(head_type: str, *, cached: bool) -> None:
    from geo_eval_harness.models.segmentation_heads import NeckedHead

    probe = SegmentationProbe(
        FourBlockViT(), _VIT_LAYERS, NUM_CLASSES, head_type=head_type, hidden_dim=16, neck="vit"
    )
    loader = DataLoader(
        TensorDataset(torch.randn(4, 3, 64, 64), torch.randint(0, NUM_CLASSES, (4, 64, 64))),
        batch_size=2,
    )
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu", lr_scheduler="none")
    neck_before = {n: p.clone() for n, p in probe.head.neck.named_parameters()}

    assert isinstance(probe.head, NeckedHead)
    assert probe(torch.randn(2, 3, 64, 64)).shape == (2, NUM_CLASSES, 64, 64)
    _fit_upernet(solver, probe, loader, batch_size=2, cached=cached)
    assert any(not torch.equal(p, neck_before[n]) for n, p in probe.head.neck.named_parameters())


def test_vit_fine_neck_takes_the_finest_level_from_the_last_input() -> None:
    from geo_eval_harness.models.segmentation_heads import ViTNeck

    neck = ViTNeck([8] * 4, input_norm="none", native_finest=True)
    trunk = [torch.randn(2, 8, 14, 14) for _ in range(3)]
    fine = torch.randn(2, 8, 56, 56)

    levels = neck([*trunk, fine])
    assert [tuple(f.shape[-2:]) for f in levels] == [(7, 7), (14, 14), (28, 28), (56, 56)]
    torch.testing.assert_close(levels[-1], fine)
    assert neck([*trunk, torch.randn(2, 8, 14, 14)])[-1].shape[-2:] == (56, 56)


def test_vit_neck_builds_a_simple_pyramid_from_one_map() -> None:
    from geo_eval_harness.models.segmentation_heads import ViTNeck

    neck = ViTNeck([8], input_norm="none")
    feature = torch.randn(2, 8, 14, 14)

    levels = neck([feature])
    assert [tuple(f.shape[-2:]) for f in levels] == [(7, 7), (14, 14), (28, 28), (56, 56)]
    torch.testing.assert_close(levels[1], feature)
    with pytest.raises(ValueError, match="native_finest needs 4 inputs"):
        ViTNeck([8], native_finest=True)


@pytest.mark.parametrize("head_type", ["linear", "upernet", "unet"])
def test_probe_vit_neck_trains_from_a_single_layer(head_type: str) -> None:
    probe = SegmentationProbe(
        FourBlockViT(), ["blocks.3"], NUM_CLASSES, head_type=head_type, hidden_dim=16, neck="vit"
    )
    loader = DataLoader(
        TensorDataset(torch.randn(4, 3, 64, 64), torch.randint(0, NUM_CLASSES, (4, 64, 64))),
        batch_size=2,
    )
    solver = SegmentationSolver(probe, NUM_CLASSES, device="cpu", lr_scheduler="none")

    assert probe(torch.randn(2, 3, 64, 64)).shape == (2, NUM_CLASSES, 64, 64)
    _fit_upernet(solver, probe, loader, batch_size=2, cached=False)
    with pytest.raises(ValueError, match="4 layers sharing one resolution"):
        SegmentationProbe(
            FourBlockViT(), ["blocks.3"], NUM_CLASSES, head_type="upernet", neck="vit_fine"
        )


class FineOutputViT(FourBlockViT):
    """Three trunk blocks on a 16-pixel grid plus a fine output block on a 4-pixel grid."""

    def __init__(self) -> None:
        super().__init__()
        self.fine = nn.Conv2d(3, 8, kernel_size=4, stride=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trunk = super().forward(x)
        return trunk.mean() + self.fine(x).flatten(2).transpose(1, 2)


def test_probe_vit_fine_neck_accepts_a_finer_last_layer() -> None:
    layers = ["blocks.3", "blocks.2", "blocks.1", "fine"]
    probe = SegmentationProbe(
        FineOutputViT(), layers, NUM_CLASSES, head_type="upernet", hidden_dim=16, neck="vit_fine"
    )
    assert probe.feature_hw_list == [(14, 14)] * 3 + [(56, 56)]
    assert probe(torch.randn(2, 3, 64, 64)).shape == (2, NUM_CLASSES, 64, 64)
    with pytest.raises(ValueError, match="4 layers sharing one resolution"):
        SegmentationProbe(
            FineOutputViT(), layers, NUM_CLASSES, head_type="upernet", hidden_dim=16, neck="vit"
        )


def test_probe_vit_neck_rejects_pyramid_layers_and_other_heads() -> None:
    with pytest.raises(ValueError, match="4 layers sharing one resolution"):
        SegmentationProbe(
            MockBackbone4Layer(),
            ["layer4", "layer3", "layer2", "layer1"],
            NUM_CLASSES,
            head_type="upernet",
            hidden_dim=16,
            neck="vit",
        )
    with pytest.raises(ValueError, match="requires head in"):
        SegmentationProbe(FourBlockViT(), _VIT_LAYERS, NUM_CLASSES, head_type="dpt", neck="vit")
    with pytest.raises(ValueError, match="Unknown neck"):
        SegmentationProbe(FourBlockViT(), _VIT_LAYERS, NUM_CLASSES, head_type="fpn", neck="cnn")


def test_build_seg_probe_and_solver_attaches_the_configured_neck() -> None:
    from geo_eval_harness.models.segmentation_heads import NeckedHead

    config = SegmentationConfig(head="upernet", neck="vit", layers=_VIT_LAYERS)
    probe, _ = build_seg_probe_and_solver(FourBlockViT(), NUM_CLASSES, config, torch.device("cpu"))

    assert isinstance(probe.head, NeckedHead)


def test_head_dropout_sits_before_the_upernet_classifier_and_trains_only() -> None:
    probe = SegmentationProbe(
        FourBlockViT(),
        _VIT_LAYERS,
        NUM_CLASSES,
        head_type="upernet",
        hidden_dim=16,
        neck="vit",
        head_dropout=0.5,
    )
    classifier = probe.head.head.decoder.classifier
    assert isinstance(classifier, nn.Sequential)
    assert isinstance(classifier[0], nn.Dropout2d)
    assert classifier[0].p == 0.5
    x = torch.randn(2, 3, 64, 64)
    probe.eval()
    torch.testing.assert_close(probe(x), probe(x))
    probe.train()
    assert not torch.equal(probe(x), probe(x))
    with pytest.raises(ValueError, match="requires the upernet head"):
        SegmentationProbe(
            FourBlockViT(), _VIT_LAYERS, NUM_CLASSES, head_type="fpn", head_dropout=0.1
        )


def test_build_seg_probe_and_solver_applies_weight_decay_and_dropout() -> None:
    config = SegmentationConfig(
        head="upernet", neck="vit", layers=_VIT_LAYERS, weight_decay=0.05, head_dropout=0.2
    )
    probe, solver = build_seg_probe_and_solver(
        FourBlockViT(), NUM_CLASSES, config, torch.device("cpu")
    )
    assert {g["weight_decay"] for g in solver.optimizer.param_groups} == {0.05}
    assert probe.head.head.decoder.classifier[0].p == 0.2
    _, default = build_seg_probe_and_solver(
        FourBlockViT(),
        NUM_CLASSES,
        SegmentationConfig(head="upernet", layers=_VIT_LAYERS, neck="vit"),
        torch.device("cpu"),
    )
    assert {g["weight_decay"] for g in default.optimizer.param_groups} == {0.0}


class _StandInAnyUp(nn.Module):
    """Frozen stand-in with AnyUp's call signature: bilinear upsampling plus a frozen weight."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()), requires_grad=False)
        self.calls: list[tuple] = []

    def forward(self, guidance, features, output_size):
        self.calls.append((tuple(guidance.shape), tuple(features.shape), output_size))
        return F.interpolate(features, size=output_size, mode="bilinear") * self.weight


def test_probe_anyup_upsamples_before_the_classifier(monkeypatch) -> None:
    from geo_eval_harness.models import anyup

    stand_in = _StandInAnyUp()
    monkeypatch.setattr(anyup, "load_anyup", lambda: stand_in)
    probe = SegmentationProbe(
        FourBlockViT(),
        _VIT_LAYERS,
        NUM_CLASSES,
        head_type="upernet",
        hidden_dim=16,
        neck="vit",
        upsampler="anyup",
    )
    decoder = probe.head.head.decoder
    assert isinstance(decoder.classifier, anyup.AnyUpClassifier)
    assert probe(torch.randn(2, 3, 64, 64)).shape == (2, NUM_CLASSES, 64, 64)
    assert decoder.classifier.guidance is None
    guidance, features, size = stand_in.calls[-1]
    assert guidance == (2, 3, 64, 64)
    assert size == (64, 64)
    assert features[-2:] != (64, 64)
    probe.train()
    assert not stand_in.training
    assert decoder.classifier.classifier.training
    with pytest.raises(ValueError, match="requires the upernet head"):
        SegmentationProbe(
            FourBlockViT(), _VIT_LAYERS, NUM_CLASSES, head_type="fpn", upsampler="anyup"
        )


def test_anyup_guidance_bands_follow_wavelengths() -> None:
    from geo_eval_harness.datasets import get_bench_dataset_class
    from geo_eval_harness.datasets.base import BandSpec
    from geo_eval_harness.models.anyup import anyup_guidance, rgb_guidance_indices

    def band(name: str, wavelength: float | None, sensor: str = "s2") -> BandSpec:
        return BandSpec(sensor, name, name, mean=0, std=1, min=0, max=1, wavelength_um=wavelength)

    s2 = [band("b02", 0.49), band("b03", 0.56), band("b04", 0.665), band("b08", 0.842)]
    assert rgb_guidance_indices(s2) == (2, 1, 0)
    assert rgb_guidance_indices([band("vv", None, "sar"), band("vh", None, "sar")]) == (0, 0, 0)
    named = [band("nir", None), band("blue", None), band("green", None), band("red", None)]
    assert rgb_guidance_indices(named) == (3, 2, 1)
    coastal_first = get_bench_dataset_class("cloudsen12").resolve_band_specs("all")
    assert rgb_guidance_indices(coastal_first) == (3, 2, 1)
    aerial = get_bench_dataset_class("loveda").resolve_band_specs("all")
    assert rgb_guidance_indices(aerial) == (0, 1, 2)
    guide = anyup_guidance(torch.rand(2, 4, 8, 8) * 1000, (2, 1, 0))
    assert guide.shape == (2, 3, 8, 8)
    assert guide.abs().max() < 3


def test_anyup_chunks_large_attention_with_checkpointing(monkeypatch) -> None:
    from geo_eval_harness.models import anyup

    stand_in = _StandInAnyUp()
    classifier = nn.Conv2d(4, 2, 1)
    module = anyup.AnyUpClassifier(classifier, stand_in)
    module.guidance = torch.randn(5, 3, 16, 16)
    features = torch.randn(5, 4, 4, 4, requires_grad=True)
    whole = module(features)
    assert len(stand_in.calls) == 1
    monkeypatch.setattr(anyup, "ATTENTION_BUDGET", 4 * 16 * 16 * 4 * 4)
    monkeypatch.setattr(anyup, "CHUNK_BUDGET", 2 * 16 * 16 * 4 * 4)
    stand_in.calls.clear()
    chunked = module(features)
    chunked.sum().backward()
    assert [c[1][0] for c in stand_in.calls[:3]] == [2, 2, 1]
    torch.testing.assert_close(chunked, whole)
    assert features.grad is not None


def test_anyup_wraps_the_head_dropout_and_classifier(monkeypatch) -> None:
    from geo_eval_harness.models import anyup

    monkeypatch.setattr(anyup, "load_anyup", _StandInAnyUp)
    probe = SegmentationProbe(
        FourBlockViT(),
        _VIT_LAYERS,
        NUM_CLASSES,
        head_type="upernet",
        hidden_dim=16,
        neck="vit",
        head_dropout=0.5,
        upsampler="anyup",
    )
    wrapper = probe.head.head.decoder.classifier
    assert isinstance(wrapper, anyup.AnyUpClassifier)
    assert isinstance(wrapper.classifier, nn.Sequential)
    assert isinstance(wrapper.classifier[0], nn.Dropout2d)
    assert probe(torch.randn(2, 3, 64, 64)).shape == (2, NUM_CLASSES, 64, 64)


def _stock_and_separable_upernet(channels: int, num_classes: int):
    import copy

    from transformers.models.upernet.modeling_upernet import UperNetPyramidPoolingModule

    from geo_eval_harness.models.segmentation_heads import UPerNetHead

    torch.manual_seed(0)
    head = UPerNetHead([channels], num_classes, hidden_dim=16)
    stock = copy.deepcopy(head)
    stock.decoder.psp_modules.__class__ = UperNetPyramidPoolingModule
    return stock, head


def _loss_and_grads(head, features, masks, *, amp: bool):
    head.zero_grad()
    with torch.autocast(device_type=features.device.type, enabled=amp):
        logits = head([features], *masks.shape[-2:])
        loss = nn.functional.cross_entropy(logits, masks)
    loss.backward()
    grads = torch.cat([p.grad.flatten().float() for p in head.parameters() if p.grad is not None])
    return logits, loss.detach(), grads


@pytest.mark.parametrize(
    ("size_in", "size_out"),
    [((1, 1), (154, 88)), ((2, 2), (210, 211)), ((3, 3), (154, 88)), ((6, 6), (210, 211)),
     ((1, 5), (9, 12)), ((4, 1), (9, 12))],
)  # fmt: skip
def test_separable_bilinear_upsample_matches_interpolate(size_in, size_out) -> None:
    from geo_eval_harness.models.segmentation_heads import separable_bilinear_upsample

    x = torch.randn(2, 3, *size_in, dtype=torch.float64).float().requires_grad_()
    expected = nn.functional.interpolate(x, size=size_out, mode="bilinear", align_corners=False)
    actual = separable_bilinear_upsample(x, size_out)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    weight = torch.randn_like(expected)
    (grad_expected,) = torch.autograd.grad((expected * weight).sum(), x)
    (grad_actual,) = torch.autograd.grad((actual * weight).sum(), x)
    assert ((grad_actual - grad_expected).norm() / grad_expected.norm()).item() < 1e-5
    devices = [("cpu", torch.bfloat16)] + [("cuda", torch.float16)] * torch.cuda.is_available()
    for device, low in devices:
        with torch.autocast(device_type=device):
            y = x.detach().to(device, low)
            reference = nn.functional.interpolate(y, size=size_out, mode="bilinear")
            assert separable_bilinear_upsample(y, size_out).dtype == reference.dtype


@pytest.mark.parametrize("hw", [(154, 88), (210, 211), (13, 7)])
def test_upernet_pyramid_upsampling_matches_the_reference_head_in_float32(hw) -> None:
    stock, head = _stock_and_separable_upernet(channels=8, num_classes=3)
    features = torch.randn(3, 8, *hw)
    masks = torch.randint(0, 3, (3, hw[0] + 5, hw[1] + 3))
    stock.train(), head.train()
    ref_logits, ref_loss, ref_grads = _loss_and_grads(stock, features, masks, amp=False)
    logits, loss, grads = _loss_and_grads(head, features, masks, amp=False)
    torch.testing.assert_close(logits, ref_logits, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-6)
    # Conv weights feeding train-mode BatchNorm have ill-conditioned float32 gradients whose
    # rounding differs across platforms, so compare both heads against a float64 stock run.
    _, _, exact_grads = _loss_and_grads(stock.double(), features.double(), masks, amp=False)
    stock_error = ((ref_grads.double() - exact_grads).norm() / exact_grads.norm()).item()
    error = ((grads.double() - exact_grads).norm() / exact_grads.norm()).item()
    assert error <= 1.1 * stock_error + 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="autocast float16 path needs CUDA")
@pytest.mark.parametrize("hw", [(154, 88), (210, 211)])
def test_upernet_pyramid_upsampling_matches_the_reference_head_under_amp(hw) -> None:
    stock, head = _stock_and_separable_upernet(channels=16, num_classes=4)
    stock, head = stock.cuda().train(), head.cuda().train()
    features = torch.randn(4, 16, *hw, device="cuda")
    masks = torch.randint(0, 4, (4, 256, 256), device="cuda")
    _, _, ref_grads = _loss_and_grads(stock, features, masks, amp=False)
    stock_logits, stock_loss, stock_grads = _loss_and_grads(stock, features.half(), masks, amp=True)
    logits, loss, grads = _loss_and_grads(head, features.half(), masks, amp=True)
    assert logits.dtype == stock_logits.dtype
    with torch.autocast(device_type="cuda"):
        x = features.half()
        assert [t.dtype for t in head.decoder.psp_modules(x)] == [
            t.dtype for t in stock.decoder.psp_modules(x)
        ]
    torch.testing.assert_close(loss, stock_loss, rtol=2e-3, atol=2e-3)
    stock_error = ((stock_grads - ref_grads).norm() / ref_grads.norm()).item()
    error = ((grads - ref_grads).norm() / ref_grads.norm()).item()
    assert error <= 1.1 * stock_error + 1e-3
