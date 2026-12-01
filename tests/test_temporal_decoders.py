import pytest
import torch

from geo_eval_harness.temporal import DECODERS


def test_registry_lists_the_decoders() -> None:
    assert DECODERS.names() == ("linear", "patch_linear", "unet")


@pytest.mark.parametrize("widths", [[8], [8, 16], [8, 16, 32]])
@pytest.mark.parametrize(("grid", "output"), [((4, 4), (16, 16)), ((5, 7), (13, 11))])
def test_unet_decodes_to_the_label_grid(
    widths: list[int], grid: tuple[int, int], output: tuple[int, int]
) -> None:
    decoder = DECODERS.build("unet", in_channels=6, num_outputs=3, widths=widths)
    encoder_widths = [level[0].out_channels for level in decoder.encoder]

    logits = decoder(torch.randn(2, 6, *grid), output)

    assert logits.shape == (2, 3, *output)
    assert encoder_widths == widths


def test_unet_rejects_empty_widths() -> None:
    with pytest.raises(ValueError, match="widths"):
        DECODERS.build("unet", in_channels=6, num_outputs=3, widths=[])


def test_linear_matches_resampling_before_the_projection() -> None:
    decoder = DECODERS.build("linear", in_channels=6, num_outputs=3, widths=[128])
    embedding = torch.randn(2, 6, 4, 4)

    logits = decoder(embedding, (16, 16))

    resampled = torch.nn.functional.interpolate(
        embedding, size=(16, 16), mode="bilinear", align_corners=False
    )
    torch.testing.assert_close(logits, decoder.classifier(resampled))


def test_patch_linear_projects_each_token_to_a_pixel_block() -> None:
    decoder = DECODERS.build("patch_linear", in_channels=6, num_outputs=3, widths=[128])
    embedding = torch.randn(2, 6, 4, 4)

    logits = decoder(embedding, (16, 16))
    changed = embedding.clone()
    # A single channel, since the head layer-normalizes each token over its channels.
    changed[:, 0, 0, 0] += 1.0
    delta = (decoder(changed, (16, 16)) - logits).abs().sum(dim=(0, 1))

    assert logits.shape == (2, 3, 16, 16)
    assert decoder.head.patch_size == 4
    assert delta[:4, :4].gt(0).all()
    assert delta[4:].eq(0).all()
    assert delta[:, 4:].eq(0).all()
