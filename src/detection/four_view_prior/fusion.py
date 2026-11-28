import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.detection.four_view_prior.config import CONTRALATERAL, IPSILATERAL, FourViewConfig

FPN_CHANNELS = 256
FUSED_LEVELS = 3
SLOTS_PER_STUDY = 4
CC_SLOTS = (0, 2)


class StudentTKernel(nn.Module):
    def __init__(self, mu_mm: float, sigma_mm: float, nu: float) -> None:
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(mu_mm))
        self.log_sigma = nn.Parameter(torch.tensor(math.log(sigma_mm)))
        self.log_nu_minus_one = nn.Parameter(torch.tensor(math.log(nu - 1.0)))

    def forward(self, query_mm: Tensor, key_mm: Tensor, query_is_cc: bool) -> Tensor:
        # mu is the CC-minus-MLO nipple-distance offset, so its sign flips when the query is the MLO view
        offset = self.mu if query_is_cc else -self.mu
        z = (query_mm[:, None] - key_mm[None, :] - offset) / self.log_sigma.exp()
        nu = 1.0 + self.log_nu_minus_one.exp()
        weights = (1 + z**2 / nu).pow(-(nu + 1) / 2)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)


class LevelFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(FPN_CHANNELS, channels, 1), nn.ReLU(inplace=True))
        self.out = nn.Conv2d(3 * channels, FPN_CHANNELS, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)


class FourViewFusion(nn.Module):
    def __init__(self, cfg: FourViewConfig) -> None:
        super().__init__()
        self.levels = nn.ModuleList(LevelFusion(cfg.fusion_channels) for _ in range(FUSED_LEVELS))
        self.kernel = StudentTKernel(cfg.init_mu_mm, cfg.init_sigma_mm, cfg.init_nu)
        self.bin_mm = cfg.radial_bin_mm
        self.num_bins = int(cfg.radial_max_mm / cfg.radial_bin_mm)

    def forward(self, features: list[Tensor], nipples: Tensor, mm_per_px: Tensor, present: Tensor, stride: list[int]) -> list[Tensor]:
        bin_centres = (torch.arange(self.num_bins, device=nipples.device) + 0.5) * self.bin_mm
        fused = list(features)
        for level, (fusion, feature) in enumerate(zip(self.levels, features[:FUSED_LEVELS])):
            reduced = fusion.reduce(feature)
            bins = self.radial_bins(feature, nipples, mm_per_px, stride[level])
            context = torch.cat(
                [
                    self.ipsilateral(reduced, bins, bin_centres, present),
                    *self.contralateral(reduced, nipples, present, stride[level]),
                ],
                dim=1,
            )
            fused[level] = feature + fusion.out(context)
        return fused

    def radial_bins(self, feature: Tensor, nipples: Tensor, mm_per_px: Tensor, stride: int) -> Tensor:
        height, width = feature.shape[-2:]
        ys = (torch.arange(height, device=feature.device) + 0.5) * stride
        xs = (torch.arange(width, device=feature.device) + 0.5) * stride
        dx = xs[None, None, :] - nipples[:, 0, None, None]
        dy = ys[None, :, None] - nipples[:, 1, None, None]
        distance_mm = torch.sqrt(dx**2 + dy**2) * mm_per_px[:, None, None]
        return (distance_mm / self.bin_mm).long().clamp_(0, self.num_bins - 1)

    def ipsilateral(self, reduced: Tensor, bins: Tensor, bin_centres: Tensor, present: Tensor) -> Tensor:
        num_images, channels = reduced.shape[:2]
        flat = reduced.flatten(2)
        flat_bins = bins.flatten(1)
        profiles = flat.new_zeros(num_images, channels, self.num_bins)
        profiles.scatter_reduce_(2, flat_bins[:, None, :].expand(-1, channels, -1), flat, reduce="amax", include_self=True)
        context = torch.zeros_like(flat)
        for image in range(num_images):
            study, slot = divmod(image, SLOTS_PER_STUDY)
            partner = study * SLOTS_PER_STUDY + IPSILATERAL[slot]
            if not (present[image] and present[partner]):
                continue
            kernel = self.kernel(bin_centres, bin_centres, query_is_cc=slot in CC_SLOTS)
            smoothed = profiles[partner] @ kernel.T.to(profiles.dtype)
            context[image] = smoothed[:, flat_bins[image]]
        return context.view_as(reduced)

    def contralateral(self, reduced: Tensor, nipples: Tensor, present: Tensor, stride: int) -> tuple[Tensor, Tensor]:
        num_images, _, height, width = reduced.shape
        tolerant = F.max_pool2d(reduced, kernel_size=3, stride=1, padding=1)
        aligned = torch.zeros_like(reduced)
        paired = torch.zeros(num_images, device=reduced.device, dtype=reduced.dtype)
        ys = (torch.arange(height, device=reduced.device) + 0.5) * stride
        xs = (torch.arange(width, device=reduced.device) + 0.5) * stride
        for image in range(num_images):
            study, slot = divmod(image, SLOTS_PER_STUDY)
            other = study * SLOTS_PER_STUDY + CONTRALATERAL[slot]
            if not (present[image] and present[other]):
                continue
            paired[image] = 1
            # chest wall sits at x = 0 in both canvases; scale by nipple depth and anchor at the nipple row
            ratio = nipples[other, 0] / nipples[image, 0].clamp_min(1.0)
            source_x = xs * ratio
            source_y = nipples[other, 1] + (ys - nipples[image, 1]) * ratio
            grid = torch.stack(torch.meshgrid(source_y, source_x, indexing="ij")[::-1], dim=-1)
            grid = grid / grid.new_tensor([width * stride, height * stride]) * 2 - 1
            aligned[image] = F.grid_sample(
                tolerant[other : other + 1], grid[None].to(tolerant.dtype), align_corners=False, padding_mode="zeros"
            )[0]
        return aligned, (reduced - aligned).abs() * paired[:, None, None, None]
