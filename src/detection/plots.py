from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import torch
from torchvision.ops import box_iou

from src.detection.metrics import FROC_FP_RATES, ClassCurves

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GROUND_TRUTH = "#1baf7a"
DPI = 200


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.labelcolor": INK_SECONDARY,
        }
    )


def _series_color(class_names: list[str], name: str) -> str:
    return SERIES[class_names.index(name) % len(SERIES)]


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _suptitle(fig: plt.Figure, title: str, subtitle: str, header_inches: float = 0.85) -> None:
    height = fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - header_inches / height))
    fig.text(0.01, 1 - 0.12 / height, title, ha="left", va="top", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.01, 1 - 0.45 / height, subtitle, ha="left", va="top", fontsize=10, color=INK_SECONDARY)


def plot_training_history(history: pd.DataFrame, class_names: list[str], select_metric: str, path: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    best_epoch = int(history.loc[history[f"val/{select_metric}"].idxmax(), "epoch"])
    panels = [
        (axes[0, 0], "Training loss", [("Total loss", "train/loss", INK_SECONDARY)]),
        (axes[0, 1], "Validation mAP50", _class_series(class_names, "val/map50")),
        (axes[1, 0], "Validation recall at 0.5 FP / image", _class_series(class_names, "val/froc@0.5")),
        (axes[1, 1], "Validation image-level AUC", _class_series(class_names, "val/image_auc")),
    ]
    for ax, title, series in panels:
        for label, column, color in series:
            ax.plot(history.epoch, history[column], color=color, label=label)
        ax.axvline(best_epoch, color=BASELINE, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, max(2, history.epoch.max()))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(series) > 1:
            ax.legend(loc="lower right")
    for ax in axes.flat[1:]:
        ax.set_ylim(0, 1)
    label_on_left = best_epoch > (history.epoch.max() + 1) / 2
    axes[0, 1].annotate(
        f"best epoch {best_epoch}", (best_epoch, 0.97), xytext=(-5 if label_on_left else 5, 0),
        textcoords="offset points", color=INK_MUTED, fontsize=9, va="top", ha="right" if label_on_left else "left",
    )
    _suptitle(fig, "Training progress", f"Selection metric: val {select_metric} (EMA weights) · vertical line = best epoch")
    _save(fig, path)


def _class_series(class_names: list[str], prefix: str) -> list[tuple[str, str, str]]:
    return [(name, f"{prefix}/{name}", _series_color(class_names, name)) for name in class_names]


def plot_froc(curves: dict[str, ClassCurves], metrics: dict, split: str, froc_iou: float, path: Path) -> None:
    apply_style()
    class_names = list(curves)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
    for name, curve in curves.items():
        color = _series_color(class_names, name)
        keep = curve.froc_fp_per_image > 0
        ax.plot(curve.froc_fp_per_image[keep], curve.froc_recall[keep], color=color, label=f"{name} (n={curve.num_lesions})")
        recalls = [metrics[f"froc@{rate}/{name}"] for rate in FROC_FP_RATES]
        ax.scatter(FROC_FP_RATES, recalls, s=42, color=color, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(f"{recalls[2]:.2f}", (0.5, recalls[2]), xytext=(-8, 8), textcoords="offset points",
                    color=INK_SECONDARY, fontsize=9, ha="right")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 4)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4], ["0.05", "0.1", "0.25", "0.5", "1", "2", "4"])
    ax.set_xlabel("False positives per image")
    ax.set_ylabel("Lesion recall")
    ax.legend(loc="upper left")
    _suptitle(fig, f"{split.capitalize()} · FROC", f"Hit = IoU ≥ {froc_iou} · dots at 0.1 / 0.25 / 0.5 / 1 FP per image, label = recall at 0.5")
    _save(fig, path)


def plot_precision_recall(curves: dict[str, ClassCurves], metrics: dict, split: str, path: Path) -> None:
    apply_style()
    class_names = list(curves)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
    for name, curve in curves.items():
        ax.plot(curve.pr_recall, curve.pr_precision, color=_series_color(class_names, name),
                label=f"{name} · AP50 {metrics[f'map50/{name}']:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    _suptitle(fig, f"{split.capitalize()} · Precision–recall", f"IoU ≥ 0.5 · mAP50 (mean over classes) = {metrics['map50']:.3f}")
    _save(fig, path)


def plot_image_roc(curves: dict[str, ClassCurves], metrics: dict, split: str, path: Path) -> None:
    apply_style()
    class_names = list(curves)
    fig, ax = plt.subplots(figsize=(5.8, 5.4), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=BASELINE, linewidth=1)
    for name, curve in curves.items():
        ax.plot(curve.roc_fpr, curve.roc_tpr, color=_series_color(class_names, name),
                label=f"{name} · AUC {metrics[f'image_auc/{name}']:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate (images)")
    ax.set_ylabel("True positive rate (images)")
    ax.legend(loc="lower right")
    _suptitle(fig, f"{split.capitalize()} · Image-level ROC", "Image score = highest box score for the class")
    _save(fig, path)


PAIRS_PER_ROW = 3
FIGURE_WIDTH = 15.0
PANEL_HEADER_INCHES = 1.0
MAX_CAPTION_LINES = 4


def plot_examples(
    images: list[np.ndarray],
    ground_truths: list[dict],
    predictions: list[dict],
    titles: list[str],
    thresholds: dict[int, float],
    class_names: list[str],
    split: str,
    path: Path,
) -> None:
    apply_style()
    drawn = [_predictions_to_draw(pred, thresholds) for pred in predictions]
    extents = [_content_extent(img, gt, d) for img, gt, d in zip(images, ground_truths, drawn)]
    width_ratios = ([1, 1, 0.12] * PAIRS_PER_ROW)[:-1]
    panel_width = FIGURE_WIDTH / sum(width_ratios)
    row_height = panel_width * float(np.median([h / w for h, w in extents])) + PANEL_HEADER_INCHES
    rows = int(np.ceil(len(images) / PAIRS_PER_ROW))

    fig = plt.figure(figsize=(FIGURE_WIDTH, row_height * rows + 1.4), layout="constrained")
    grid = fig.add_gridspec(rows, len(width_ratios), width_ratios=width_ratios)
    for idx, (image, gt, to_draw, extent, title) in enumerate(zip(images, ground_truths, drawn, extents, titles)):
        row, pair = divmod(idx, PAIRS_PER_ROW)
        gt_ax, pred_ax = fig.add_subplot(grid[row, 3 * pair]), fig.add_subplot(grid[row, 3 * pair + 1])
        _draw_ground_truth_panel(gt_ax, image, extent, gt, class_names, title)
        _draw_prediction_panel(pred_ax, image, extent, gt, to_draw, class_names)
    legend = [Rectangle((0, 0), 1, 1, fill=False, edgecolor=GROUND_TRUTH, linewidth=2, label="Ground truth")]
    legend += [Rectangle((0, 0), 1, 1, fill=False, edgecolor=SERIES[i], linewidth=2, label=f"Predicted {n}") for i, n in enumerate(class_names)]
    legend += [Rectangle((0, 0), 1, 1, fill=False, edgecolor=INK_MUTED, linewidth=1.2, linestyle="--", label="Top-1, below cut-off")]
    fig.legend(handles=legend, loc="outside lower center", ncol=len(legend))
    _suptitle(
        fig,
        f"{split.capitalize()} · Example detections",
        "Each pair: ground truth (left) | prediction (right) · predictions at each class's 0.5 FP / image cut-off · "
        "IoU = overlap with the best same-class ground-truth box",
    )
    _save(fig, path)


def _predictions_to_draw(pred: dict, thresholds: dict[int, float]) -> list[tuple[list[float], int, float, bool]]:
    kept = [
        (box, label, score, False)
        for box, label, score in zip(pred["boxes"].tolist(), pred["labels"].tolist(), pred["scores"].tolist())
        if score >= thresholds[label]
    ]
    if kept or not len(pred["scores"]):
        return kept
    top = int(pred["scores"].argmax())
    return [(pred["boxes"][top].tolist(), int(pred["labels"][top]), float(pred["scores"][top]), True)]


def _content_extent(image: np.ndarray, gt: dict, drawn: list) -> tuple[int, int]:
    rows, cols = np.flatnonzero(image.any(axis=1)), np.flatnonzero(image.any(axis=0))
    height = rows.max() + 1 if len(rows) else image.shape[0]
    width = cols.max() + 1 if len(cols) else image.shape[1]
    boxes = gt["boxes"].tolist() + [box for box, *_ in drawn]
    for x0, y0, x1, y1 in boxes:
        height, width = max(height, y1), max(width, x1)
    return int(min(image.shape[0], height + 8)), int(min(image.shape[1], width + 8))


def _draw_ground_truth_panel(
    ax: plt.Axes, image: np.ndarray, extent: tuple[int, int], gt: dict, class_names: list[str], title: str
) -> None:
    _show_image(ax, image, extent)
    ax.set_title(f"{title}\nGround truth", fontsize=9, fontweight="normal", color=INK_SECONDARY, loc="left")
    merged = _merge_labels_per_box(gt, class_names)
    lines = []
    for number, (box, names) in enumerate(merged.items(), start=1):
        _draw_box(ax, list(box), GROUND_TRUTH, str(number))
        lines.append(f"{number} · " + " + ".join(names))
    _panel_caption(ax, lines or ["no lesion"])


def _draw_prediction_panel(
    ax: plt.Axes, image: np.ndarray, extent: tuple[int, int], gt: dict, drawn: list, class_names: list[str]
) -> None:
    _show_image(ax, image, extent)
    ax.set_title("\nPrediction", fontsize=9, fontweight="normal", color=INK_SECONDARY, loc="left")
    lines = []
    for number, (box, label, score, below_cutoff) in reversed(list(enumerate(drawn, start=1))):
        text = f"{number} · {class_names[label]} {score:.2f}{_best_iou_text(box, label, gt)}"
        if below_cutoff:
            _draw_box(ax, box, INK_MUTED, str(number), linestyle="--", linewidth=1.2)
            text += " (below cut-off)"
        else:
            _draw_box(ax, box, SERIES[label], str(number))
        lines.insert(0, text)
    _panel_caption(ax, lines or ["no detections"])


def _best_iou_text(box: list[float], label: int, gt: dict) -> str:
    same_class = gt["boxes"][gt["labels"] == label]
    if not len(same_class):
        return " · FP"
    return f" · IoU {float(box_iou(torch.tensor([box]), same_class).max()):.2f}"


def _show_image(ax: plt.Axes, image: np.ndarray, extent: tuple[int, int]) -> None:
    height, width = extent
    ax.imshow(image[:height, :width], cmap="gray", vmin=0, vmax=255)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.axis("off")


def _panel_caption(ax: plt.Axes, lines: list[str]) -> None:
    if len(lines) > MAX_CAPTION_LINES:
        lines = lines[: MAX_CAPTION_LINES - 1] + [f"+{len(lines) - MAX_CAPTION_LINES + 1} more"]
    ax.text(0, -0.015, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color=INK, linespacing=1.4)


def _merge_labels_per_box(gt: dict, class_names: list[str]) -> dict[tuple, list[str]]:
    merged: dict[tuple, list[str]] = {}
    for box, label in zip(gt["boxes"].tolist(), gt["labels"].tolist()):
        merged.setdefault(tuple(round(v, 1) for v in box), []).append(class_names[label])
    return merged


def _draw_box(
    ax: plt.Axes, box: list[float], color: str, tag: str, linestyle: str = "-", linewidth: float = 1.6
) -> None:
    x0, y0, x1, y1 = box
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=linewidth, linestyle=linestyle))
    ax.text(x0, y0, tag, color=INK, fontsize=7, ha="right", va="bottom", fontweight="bold",
            bbox={"facecolor": SURFACE, "edgecolor": color, "boxstyle": "round,pad=0.15", "linewidth": 1})


def plot_metrics_table(split_metrics: dict[str, dict], class_names: list[str], path: Path) -> None:
    apply_style()
    rows = [("mAP50", "map50"), *[(f"Recall @ {r} FP/img", f"froc@{r}") for r in FROC_FP_RATES], ("Image AUC", "image_auc")]
    columns = [(split, name) for split in split_metrics for name in class_names]
    cell_text = [
        [_format(split_metrics[split].get(f"{key}/{name}")) for split, name in columns] for _, key in rows
    ]
    fig, ax = plt.subplots(figsize=(2.2 + 1.5 * len(columns), 0.42 * (len(rows) + 1.5)), layout="constrained")
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        rowLabels=[label for label, _ in rows],
        colLabels=[f"{split.capitalize()}\n{name}" for split, name in columns],
        cellLoc="center",
        bbox=[0.2, 0, 0.8, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor(SURFACE)
        cell.get_text().set_color(INK if row > 0 and col >= 0 else INK_SECONDARY)
        if row == 0:
            cell.get_text().set_fontweight("bold")
    _suptitle(fig, "Metrics summary", "Best checkpoint (EMA) · recall = FROC lesion recall", header_inches=0.75)
    _save(fig, path)


def _format(value: float | None) -> str:
    return "–" if value is None or np.isnan(value) else f"{value:.3f}"
