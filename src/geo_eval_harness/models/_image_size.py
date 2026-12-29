"""Square-input resizing and input-size checks shared by the model wrappers."""

import torch
import torch.nn.functional as F


def resize_to_square(images: torch.Tensor, size: int | None) -> torch.Tensor:
    """Bilinearly resize to ``size`` x ``size``; ``None`` or a matching size returns ``images``."""
    if size is None or tuple(images.shape[-2:]) == (size, size):
        return images
    return F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)


def validate_fixed_img_size(
    name: str,
    img_size: int,
    patch_size: int,
    *,
    auto_resize: bool = False,
    target_size: int | None = None,
) -> None:
    """Reject an ``img_size`` that the patch grid or the configured resize cannot honor."""
    if isinstance(img_size, bool) or not isinstance(img_size, int) or img_size <= 0:
        raise ValueError(f"{name} img_size must be a positive integer, got {img_size!r}.")
    if img_size % patch_size:
        lower = img_size // patch_size * patch_size
        raise ValueError(
            f"{name} img_size must be a multiple of the patch size {patch_size}, got {img_size}; "
            f"the nearest valid sizes are {lower} and {lower + patch_size}."
        )
    if auto_resize and target_size != img_size:
        raise ValueError(
            f"{name} img_size={img_size} needs target_size={img_size} (or auto_resize: false), "
            f"got target_size={target_size}."
        )


def require_input_size(name: str, images: torch.Tensor, img_size: int) -> None:
    """Reject inputs whose spatial size differs from the one the backbone was built for."""
    if tuple(images.shape[-2:]) != (img_size, img_size):
        raise ValueError(
            f"{name} was built for {img_size}x{img_size} inputs, got {tuple(images.shape[-2:])}."
        )


def require_square_tiles(name: str, images: torch.Tensor) -> int:
    """Return the side of square ``(B, C, H, W)`` tiles, rejecting any other shape."""
    side = images.shape[-1]
    if images.ndim != 4 or images.shape[-2] != side:
        raise ValueError(f"{name} needs square (B, C, H, W) tiles; got {tuple(images.shape)}.")
    return side
