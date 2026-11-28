import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoTokenizer

GROUNDING_MODEL_TYPES = {
    "grounding-dino": "transformers.models.grounding_dino.modeling_grounding_dino",
    "mm-grounding-dino": "transformers.models.mm_grounding_dino.modeling_mm_grounding_dino",
}
CHECKPOINT_FILE = "model.pt"
META_FILE = "detector.json"
PROBABILITY_EPS = 1e-6


def is_grounding_model(model_name: str) -> bool:
    return AutoConfig.from_pretrained(model_name).model_type in GROUNDING_MODEL_TYPES


class GroundingDetector(nn.Module):
    # Open-vocabulary detector: classes are the phrases of a fixed prompt "mass. calcification. ...",
    # so no classification head is replaced and the pretrained text-region alignment is kept.
    def __init__(self, model_name: str, class_names: list[str]) -> None:
        super().__init__()
        self.model_name = model_name
        self.class_names = list(class_names)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name)
        module = importlib.import_module(GROUNDING_MODEL_TYPES[self.model.config.model_type])
        self._build_label_maps = module.build_label_maps
        prompt = ". ".join(name.lower() for name in self.class_names) + "."
        tokens = AutoTokenizer.from_pretrained(model_name)(prompt, return_tensors="pt")
        self.register_buffer("input_ids", tokens.input_ids, persistent=False)
        self.register_buffer("attention_mask", tokens.attention_mask, persistent=False)
        self.register_buffer("token_type_ids", tokens.token_type_ids, persistent=False)

    @classmethod
    def from_pretrained(cls, directory: Path) -> "GroundingDetector":
        meta = json.loads((Path(directory) / META_FILE).read_text())
        detector = cls(meta["model_name"], meta["class_names"])
        detector.load_state_dict(torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu"))
        return detector

    def save_pretrained(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / CHECKPOINT_FILE)
        (directory / META_FILE).write_text(json.dumps({"model_name": self.model_name, "class_names": self.class_names}))

    def forward(self, pixel_values: torch.Tensor, labels: Optional[list[dict]] = None) -> SimpleNamespace:
        batch = len(pixel_values)
        outputs = self.model(
            pixel_values=pixel_values,
            input_ids=self.input_ids.expand(batch, -1),
            attention_mask=self.attention_mask.expand(batch, -1),
            token_type_ids=self.token_type_ids.expand(batch, -1),
            labels=labels,
        )
        if labels is not None:
            return SimpleNamespace(loss=outputs.loss, loss_dict=outputs.loss_dict)
        return SimpleNamespace(logits=self._class_logits(outputs.logits), pred_boxes=outputs.pred_boxes)

    def _class_logits(self, token_logits: torch.Tensor) -> torch.Tensor:
        # class score = max token probability within the class phrase (Grounding DINO post-processing)
        label_maps = self._build_label_maps(token_logits, self.input_ids)[0].to(token_logits.dtype)
        token_probs = token_logits.sigmoid().unsqueeze(2) * label_maps
        class_probs = token_probs.amax(dim=-1).clamp(PROBABILITY_EPS, 1 - PROBABILITY_EPS)
        return torch.logit(class_probs)
