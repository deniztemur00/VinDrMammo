import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.ops import roi_align


def canvas_to_native(boxes: Tensor, native_scale: Tensor) -> Tensor:
    return boxes / native_scale.repeat(2)


def native_to_canvas(boxes: Tensor, native_scale: Tensor) -> Tensor:
    return boxes * native_scale.repeat(2)


def crop_windows(native_boxes: Tensor, mm_per_px: float, context: float, min_mm: float) -> Tensor:
    centre = (native_boxes[:, :2] + native_boxes[:, 2:]) / 2
    longest = (native_boxes[:, 2:] - native_boxes[:, :2]).amax(dim=1)
    half = (longest * context).clamp(min=min_mm / mm_per_px) / 2
    return torch.cat([centre - half[:, None], centre + half[:, None]], dim=1)


def stack_natives(natives: list[Tensor]) -> Tensor:
    height = max(n.shape[0] for n in natives)
    width = max(n.shape[1] for n in natives)
    padded = [F.pad(n, (0, width - n.shape[1], 0, height - n.shape[0])) for n in natives]
    return torch.stack(padded)[:, None].float().div_(255.0)


def cut_crops(native_batch: Tensor, windows: list[Tensor], size: int) -> Tensor:
    return roi_align(native_batch, [w.float() for w in windows], output_size=size, spatial_scale=1.0, sampling_ratio=-1, aligned=True)
