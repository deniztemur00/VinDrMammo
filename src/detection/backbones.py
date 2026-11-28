from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MAMMO_CLIP_REPO = "shawn24/Mammo-CLIP"
MAMMO_CLIP_B5_FILE = "Pre-trained-checkpoints/b5-model-best-epoch-7.tar"
MAMMO_CLIP_TIMM_NAME = "tf_efficientnet_b5_ns"
MAMMO_CLIP_MEAN = 0.3089279
MAMMO_CLIP_STD = 0.25053555408335154

STEM_KEYS = {"_conv_stem": "conv_stem", "_bn0": "bn1"}
DEPTHWISE_SEPARABLE_KEYS = {
    "_depthwise_conv": "conv_dw",
    "_bn1": "bn1",
    "_se_reduce": "se.conv_reduce",
    "_se_expand": "se.conv_expand",
    "_project_conv": "conv_pw",
    "_bn2": "bn2",
}
INVERTED_RESIDUAL_KEYS = {
    "_expand_conv": "conv_pw",
    "_bn0": "bn1",
    "_depthwise_conv": "conv_dw",
    "_bn1": "bn2",
    "_se_reduce": "se.conv_reduce",
    "_se_expand": "se.conv_expand",
    "_project_conv": "conv_pwl",
    "_bn2": "bn3",
}


def load_mammo_clip_image_encoder(checkpoint_path: str) -> dict[str, torch.Tensor]:
    # official checkpoint pickles an omegaconf config, so weights_only loading is impossible
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    prefix = "image_encoder."
    return {k[len(prefix):]: v for k, v in checkpoint["model"].items() if k.startswith(prefix)}


def efficientnet_pytorch_to_timm(state_dict: dict[str, torch.Tensor], timm_block_names: list[str]) -> dict[str, torch.Tensor]:
    converted = {}
    for key, value in state_dict.items():
        module, _, param = key.rpartition(".")
        top = module.split(".")[0]
        if top in STEM_KEYS and module == top:
            converted[f"{STEM_KEYS[top]}.{param}"] = value
        elif top == "_blocks":
            _, index, layer = module.split(".", 2)
            has_expansion = f"_blocks.{index}._expand_conv.weight" in state_dict
            renames = INVERTED_RESIDUAL_KEYS if has_expansion else DEPTHWISE_SEPARABLE_KEYS
            converted[f"{timm_block_names[int(index)]}.{renames[layer]}.{param}"] = value
    return converted


def timm_block_names(timm_model: torch.nn.Module) -> list[str]:
    return [f"blocks.{stage}.{block}" for stage, blocks in enumerate(timm_model.blocks) for block in range(len(blocks))]


def mammo_clip_timm_weights(cache_dir: Path) -> Path:
    target = cache_dir / "mammo_clip_b5_upmc_timm.safetensors"
    if target.exists():
        return target
    import timm
    from huggingface_hub import hf_hub_download

    source = load_mammo_clip_image_encoder(hf_hub_download(MAMMO_CLIP_REPO, MAMMO_CLIP_B5_FILE))
    timm_model = timm.create_model(MAMMO_CLIP_TIMM_NAME, pretrained=False)
    converted = efficientnet_pytorch_to_timm(source, timm_block_names(timm_model))
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in converted.items()}, str(target))
    return target


def load_timm_backbone_weights(timm_backbone: torch.nn.Module, weights_path: Path) -> list[str]:
    state = load_file(str(weights_path))
    own = timm_backbone.state_dict()
    usable = {k: v for k, v in state.items() if k in own}
    missing = [k for k in own if k not in usable and not k.endswith("num_batches_tracked")]
    timm_backbone.load_state_dict(usable, strict=False)
    return missing
