import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, BertConfig, BertModel, CLIPModel, CLIPTokenizer
from ultralytics.nn.tasks import DetectionModel, WorldModel, load_checkpoint
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.downloads import attempt_download_asset
from ultralytics.utils.nms import non_max_suppression

ULTRALYTICS_PREFIX = "ultralytics/"
SCORE_THRESHOLD = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 100
CHECKPOINT_FILE = "model.pt"
META_FILE = "detector.json"
# ultralytics YOLO-World default text encoder is clip:ViT-B/32; same weights via transformers
CLIP_TEXT_MODEL = "openai/clip-vit-base-patch32"
# MedROV replaces the CLIP text encoder with BiomedCLIP's (PubMedBERT + MLP projection, CLS pooling)
BIOMEDCLIP = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOMEDCLIP_WEIGHTS = ("medrov",)


class UltralyticsDetector(nn.Module):
    # Built like ultralytics' own fine-tuning: DetectionModel(yaml, nc) + model.load(COCO checkpoint)
    def __init__(self, weights_name: str, class_names: list[str], weights_dir: str) -> None:
        super().__init__()
        self.weights_name = weights_name
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)
        self.weights_dir = weights_dir
        pretrained, _ = load_checkpoint(attempt_download_asset(str(Path(weights_dir) / weights_name)))
        model_class = WorldModel if isinstance(pretrained, WorldModel) else DetectionModel
        self.model = model_class(pretrained.yaml, nc=self.num_classes, verbose=False)
        self.model.load(pretrained, verbose=False)
        self.model.args = DEFAULT_CFG
        if self.is_world:
            encode = biomedclip_text_embeddings if weights_name.startswith(BIOMEDCLIP_WEIGHTS) else clip_text_embeddings
            self.model.txt_feats = encode([name.lower() for name in self.class_names]).unsqueeze(0)

    @property
    def is_world(self) -> bool:
        return isinstance(self.model, WorldModel)

    @classmethod
    def from_pretrained(cls, directory: Path) -> "UltralyticsDetector":
        meta = json.loads((Path(directory) / META_FILE).read_text())
        detector = cls(meta["weights_name"], meta["class_names"], meta["weights_dir"])
        detector.load_state_dict(torch.load(Path(directory) / CHECKPOINT_FILE, map_location="cpu"))
        return detector

    def save_pretrained(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / CHECKPOINT_FILE)
        meta = {"weights_name": self.weights_name, "class_names": self.class_names, "weights_dir": self.weights_dir}
        (directory / META_FILE).write_text(json.dumps(meta))

    def forward(self, pixel_values: torch.Tensor, labels: list[dict]) -> SimpleNamespace:
        batch = _ultralytics_batch(pixel_values, labels)
        if self.is_world:
            batch["txt_feats"] = self.model.txt_feats.expand(len(pixel_values), -1, -1)
        loss, items = self.model.loss(batch)
        names = ("loss_box", "loss_cls", "loss_dfl")
        loss_dict = items if isinstance(items, dict) else dict(zip(names, items))
        return SimpleNamespace(loss=loss.sum(), loss_dict=loss_dict)

    @torch.no_grad()
    def predict(self, pixel_values: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        raw = self.model(pixel_values)
        raw = raw[0] if isinstance(raw, (tuple, list)) else raw
        detections = non_max_suppression(
            raw.float(), conf_thres=SCORE_THRESHOLD, iou_thres=NMS_IOU, max_det=MAX_DETECTIONS, nc=self.num_classes
        )
        return [{"boxes": d[:, :4].cpu(), "scores": d[:, 4].cpu(), "labels": d[:, 5].long().cpu()} for d in detections]


@torch.no_grad()
def clip_text_embeddings(names: list[str]) -> torch.Tensor:
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_TEXT_MODEL)
    clip = CLIPModel.from_pretrained(CLIP_TEXT_MODEL).eval()
    tokens = tokenizer(names, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    return _unit(clip.get_text_features(**tokens).pooler_output)


@torch.no_grad()
def biomedclip_text_embeddings(names: list[str]) -> torch.Tensor:
    text_cfg = json.loads(Path(hf_hub_download(BIOMEDCLIP, "open_clip_config.json")).read_text())["model_cfg"]["text_cfg"]
    state = torch.load(hf_hub_download(BIOMEDCLIP, "open_clip_pytorch_model.bin"), map_location="cpu", weights_only=True)
    bert = BertModel(BertConfig.from_pretrained(text_cfg["hf_model_name"]), add_pooling_layer=False).eval()
    bert.load_state_dict(_with_prefix(state, "text.transformer.", drop=("embeddings.position_ids",)))
    projection = nn.Sequential(nn.Linear(768, 640, bias=False), nn.GELU(), nn.Linear(640, 512, bias=False)).eval()
    projection.load_state_dict(_with_prefix(state, "text.proj."))
    tokenizer = AutoTokenizer.from_pretrained(text_cfg["hf_tokenizer_name"])
    tokens = tokenizer(names, padding="max_length", max_length=text_cfg["context_length"], truncation=True, return_tensors="pt")
    cls_hidden = bert(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state[:, 0]
    return _unit(projection(cls_hidden))


def _with_prefix(state: dict, prefix: str, drop: tuple[str, ...] = ()) -> dict:
    return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix) and k.removeprefix(prefix) not in drop}


def _unit(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(p=2, dim=-1, keepdim=True)


def _ultralytics_batch(pixel_values: torch.Tensor, labels: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "img": pixel_values,
        "batch_idx": torch.cat([torch.full((len(t["class_labels"]),), i, device=pixel_values.device) for i, t in enumerate(labels)]).float(),
        "cls": torch.cat([t["class_labels"] for t in labels]).float(),
        "bboxes": torch.cat([t["boxes"] for t in labels]).float(),
    }
