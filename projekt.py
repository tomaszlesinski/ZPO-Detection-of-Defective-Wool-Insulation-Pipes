"Project: Detection of Defective Wool Insulation Pipes"
"Rozwiazanie koncowe: EfficientNet-B0 @ 256x256 (5-Fold Stratified CV + eksport najlepszego folda ONNX)"


import os
import glob
import json
import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.models as models
import lightning as L
from sklearn.model_selection import StratifiedKFold
from typing import Dict, List, Tuple
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)
from torchmetrics.functional.classification import (
    binary_accuracy,
    binary_auroc,
    binary_average_precision,
    binary_confusion_matrix,
    binary_f1_score,
    binary_precision,
    binary_recall,
)


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 1. DANE I AUGMENTACJE

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_train_transforms(cfg: dict) -> T.Compose:
    aug = cfg["augmentations"]
    img_size = cfg["data"]["img_size"]
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=aug["hflip_p"]),
        T.RandomVerticalFlip(p=aug["vflip_p"]),
        T.Pad(aug["reflect_pad"], padding_mode="reflect"),
        T.RandomRotation(degrees=aug["rotation_deg"], interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(img_size),
        T.ColorJitter(brightness=aug["brightness"], contrast=aug["contrast"], saturation=aug["saturation"]),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        T.RandomErasing(p=aug["erasing_p"], scale=tuple(aug["erasing_scale"]), value=0),
    ])


def get_val_transforms(cfg: dict) -> T.Compose:
    img_size = cfg["data"]["img_size"]
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class WoolDataset(Dataset):
    "Zbior danych otulin: 0 - good, 1 - defect."

    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img_rgb = img.convert("RGB")
        if self.transform:
            img_rgb = self.transform(img_rgb)
        return img_rgb, torch.tensor(label, dtype=torch.float32)


def collect_samples(data_dir: str) -> List[Tuple[str, int]]:
    good_files = sorted(glob.glob(os.path.join(data_dir, "good", "*.jpg")))
    defect_files = sorted(glob.glob(os.path.join(data_dir, "defect", "*.jpg")))
    return [(p, 0) for p in good_files] + [(p, 1) for p in defect_files]


# 2. MODEL EFFICIENTNET-B0

class EfficientNetWoolClassifier(L.LightningModule):
    "Klasyfikator binarny otulin oparty na EfficientNet-B0."

    def __init__(
        self,
        dropout: float = 0.3,
        lr: float = 1e-4,
        weight_decay: float = 1e-3,
        epochs: int = 120,
        pos_weight: float = 9.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = self.net.classifier[1].in_features
        self.net.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        self.val_metrics = MetricCollection({
            "val_f1": BinaryF1Score(),
            "val_prec": BinaryPrecision(),
            "val_rec": BinaryRecall(),
            "val_acc": BinaryAccuracy(),
            "val_auprc": BinaryAveragePrecision(),
            "val_auroc": BinaryAUROC(),
        })
        self.history: List[Dict[str, float]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.criterion(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.val_metrics.update(torch.sigmoid(logits), y.long())
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute(), prog_bar=True)
        self.val_metrics.reset()

    def on_train_epoch_end(self):
        m = self.trainer.callback_metrics
        self.history.append({
            "epoch": self.current_epoch,
            "train_loss": float(m["train_loss"]),
            "val_loss": float(m["val_loss"]),
            "val_f1": float(m["val_f1"]),
            "val_prec": float(m["val_prec"]),
            "val_rec": float(m["val_rec"]),
            "val_auprc": float(m["val_auprc"]),
        })

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.epochs,
            eta_min=1e-6,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


# 3. TRENING 5-FOLD CV, EWALUACJA I KRZYWE UCZENIA

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_metrics(probs: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    "Oblicza metryki binarne wylacznie przez torchmetrics."
    p_t = torch.from_numpy(probs.astype(np.float32))
    t_t = torch.from_numpy(targets.astype(np.int64))
    cm = binary_confusion_matrix(p_t, t_t, threshold=threshold)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "threshold": float(threshold),
        "f1": float(binary_f1_score(p_t, t_t, threshold=threshold).item()),
        "precision": float(binary_precision(p_t, t_t, threshold=threshold).item()),
        "recall": float(binary_recall(p_t, t_t, threshold=threshold).item()),
        "accuracy": float(binary_accuracy(p_t, t_t, threshold=threshold).item()),
        "auprc": float(binary_average_precision(p_t, t_t).item()),
        "auroc": float(binary_auroc(p_t, t_t).item()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@torch.no_grad()
def predict_logits(model: EfficientNetWoolClassifier, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval().to(device)
    logits_all, targets_all = [], []
    for x, y in loader:
        logits_all.append(model(x.to(device, non_blocking=True)).cpu().numpy())
        targets_all.append(y.cpu().numpy())
    return np.concatenate(logits_all), np.concatenate(targets_all).astype(int)


def plot_curves(history: List[Dict[str, float]], output_path: str) -> None:
    epochs = [h["epoch"] for h in history]
    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss", linewidth=2)
    axes[0].set_title("Krzywe funkcji straty (EfficientNet-B0)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Loss")
    axes[0].grid()
    axes[0].legend()

    axes[1].plot(epochs, [h["val_f1"] for h in history], label="Val F1 (@0.5)", linewidth=2)
    axes[1].plot(epochs, [h["val_prec"] for h in history], label="Val Precision", linestyle="--")
    axes[1].plot(epochs, [h["val_rec"] for h in history], label="Val Recall", linestyle="-.")
    axes[1].plot(epochs, [h["val_auprc"] for h in history], label="Val PR-AUC", linestyle=":")
    axes[1].set_title("Metryki walidacyjne (najlepszy fold)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Wartosc")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid()
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def train_cv(cfg: dict) -> Dict:
    samples = collect_samples(cfg["data"]["data_dir"])
    labels = np.array([lbl for _, lbl in samples])
    n_folds = cfg["data"]["n_folds"]
    splits = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cfg["seed"]).split(samples, labels))

    device = get_device()
    pin = torch.cuda.is_available()
    nw = cfg["data"]["num_workers"]
    bs = cfg["data"]["batch_size"]
    t_cfg = cfg["training"]

    oof_logits = np.zeros(len(samples), dtype=np.float32)
    fold_metrics, fold_ckpts, fold_histories = [], [], []
    ckpt_dir = cfg["outputs"]["checkpoint_dir"]
    out_dir = cfg["outputs"]["output_dir"]

    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        tr_loader = DataLoader(
            WoolDataset([samples[i] for i in tr_idx], transform=get_train_transforms(cfg)),
            batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin, persistent_workers=nw > 0,
        )
        va_loader = DataLoader(
            WoolDataset([samples[i] for i in va_idx], transform=get_val_transforms(cfg)),
            batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin, persistent_workers=nw > 0,
        )

        model = EfficientNetWoolClassifier(
            dropout=cfg["model"]["dropout"],
            lr=t_cfg["lr"],
            weight_decay=t_cfg["weight_decay"],
            epochs=t_cfg["epochs"],
            pos_weight=t_cfg["pos_weight"],
        )
        ckpt_cb = ModelCheckpoint(
            dirpath=ckpt_dir,
            filename=f"fold{fold_idx}_efficientnet_b0",
            monitor="val_f1",
            mode="max",
            save_top_k=1,
            enable_version_counter=False,
        )
        es_cb = EarlyStopping(monitor="val_f1", mode="max", patience=t_cfg["patience"])
        precision = t_cfg["precision"] if torch.cuda.is_available() else "32-true"

        trainer = L.Trainer(
            max_epochs=t_cfg["epochs"],
            accelerator="auto",
            precision=precision,
            callbacks=[ckpt_cb, es_cb],
            logger=False,
            log_every_n_steps=5,
            enable_model_summary=False,
        )
        trainer.fit(model, tr_loader, va_loader)

        best_ckpt = ckpt_cb.best_model_path
        fold_ckpts.append(best_ckpt)
        fold_histories.append(model.history)

        best_model = EfficientNetWoolClassifier.load_from_checkpoint(best_ckpt, map_location=device)
        logits, targets = predict_logits(best_model, va_loader, device)
        oof_logits[va_idx] = logits
        fold_metrics.append(compute_metrics(_sigmoid(logits), targets, threshold=0.5))

    oof_probs = _sigmoid(oof_logits)
    oof_05 = compute_metrics(oof_probs, labels, threshold=0.5)

    best_fold_idx = int(np.argmax([m["f1"] for m in fold_metrics]))
    plot_curves(fold_histories[best_fold_idx], os.path.join(out_dir, "fig_curves.png"))

    summary = {
        "backbone": "efficientnet_b0",
        "img_size": cfg["data"]["img_size"],
        "n_folds": n_folds,
        "monitor": "val_f1",
        "pos_weight": t_cfg["pos_weight"],
        "rotation_deg": cfg["augmentations"]["rotation_deg"],
        "mean_fold_f1_at_0_5": float(np.mean([m["f1"] for m in fold_metrics])),
        "std_fold_f1_at_0_5": float(np.std([m["f1"] for m in fold_metrics])),
        "oof_at_0_5": oof_05,
        "best_fold_index": best_fold_idx + 1,
        "fold_checkpoints": fold_ckpts,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cv_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"5-fold CV OOF (@0.50): F1={oof_05['f1']:.4f} | P={oof_05['precision']:.4f} | R={oof_05['recall']:.4f} "
        f"| Acc={oof_05['accuracy']:.4f} | PR-AUC={oof_05['auprc']:.4f} | ROC-AUC={oof_05['auroc']:.4f}"
    )
    return summary


# 4. GRAD-CAM

class GradCAM:
    "Grad-CAM dla ostatniego bloku konwolucyjnego EfficientNet-B0 (features[-1])."

    def __init__(self, model: EfficientNetWoolClassifier):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer = model.net.features[-1]
        self._handles = [
            target_layer.register_forward_hook(lambda _m, _i, out: setattr(self, "activations", out.detach())),
            target_layer.register_full_backward_hook(lambda _m, _gi, gout: setattr(self, "gradients", gout[0].detach())),
        ]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()

    def generate(self, x: torch.Tensor) -> Tuple[np.ndarray, float]:
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()
        prob = float(torch.sigmoid(logit).item())
        logit.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1)).squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, prob


def generate_gradcam_panel(cfg: dict, fold_idx: int = 5, threshold: float = 0.5) -> None:
    "Generuje panel Grad-CAM dla 6 probek (3 TP, 1 FN, 1 FP/trudna dobra, 1 TN)."
    samples = collect_samples(cfg["data"]["data_dir"])
    labels = np.array([lbl for _, lbl in samples])
    splits = list(StratifiedKFold(n_splits=cfg["data"]["n_folds"], shuffle=True, random_state=cfg["seed"]).split(samples, labels))
    _, va_idx = splits[fold_idx - 1]
    val_samples = [samples[i] for i in va_idx]

    ckpt_path = os.path.join(cfg["outputs"]["checkpoint_dir"], f"fold{fold_idx}_efficientnet_b0.ckpt")
    device = get_device()
    model = EfficientNetWoolClassifier.load_from_checkpoint(ckpt_path, map_location=device).eval().to(device)
    val_tf = get_val_transforms(cfg)

    val_loader = DataLoader(WoolDataset(val_samples, transform=val_tf), batch_size=cfg["data"]["batch_size"], shuffle=False)
    logits, targets = predict_logits(model, val_loader, device)
    probs = _sigmoid(logits)

    tp_idx = sorted((i for i, (p, t) in enumerate(zip(probs, targets)) if t == 1 and p >= threshold), key=lambda i: probs[i], reverse=True)
    fn_idx = sorted((i for i, (p, t) in enumerate(zip(probs, targets)) if t == 1 and p < threshold), key=lambda i: probs[i])
    good_desc = sorted((i for i, t in enumerate(targets) if t == 0), key=lambda i: probs[i], reverse=True)

    tp_pick = [tp_idx[0], tp_idx[len(tp_idx) // 2], tp_idx[-1]]
    chosen_idx = tp_pick + fn_idx[:1] + [good_desc[0], good_desc[len(good_desc) // 2]]
    chosen = [val_samples[i] for i in chosen_idx]

    out_path = os.path.join(cfg["outputs"]["output_dir"], "fig_gradcam.png")
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    gcam = GradCAM(model)
    fig, axes = plt.subplots(2, 6, figsize=(15, 6))
    for k, (path, label) in enumerate(chosen):
        with Image.open(path) as im:
            raw = im.convert("RGB")
        heatmap, prob = gcam.generate(val_tf(raw).unsqueeze(0).to(device))
        pred = 1 if prob >= threshold else 0
        tag = {(1, 1): "TP", (1, 0): "FN", (0, 1): "FP", (0, 0): "TN"}[(label, pred)]
        color = "green" if label == pred else "red"
        parts = os.path.basename(path).split("_")
        dims = f"{parts[0].replace('diameter', '')}/{parts[1].replace('wall', '')} mm"

        axes[0, k].imshow(raw)
        axes[0, k].set_title(
            f"GT: {'WADA' if label == 1 else 'DOBRA'} ({tag})\n{dims}",
            fontsize=10, color=color, pad=6,
        )
        axes[0, k].axis("off")

        hm_res = Image.fromarray(np.uint8(255 * heatmap)).resize(raw.size, Image.BILINEAR)
        axes[1, k].imshow(raw)
        axes[1, k].imshow(np.array(hm_res), cmap="jet", alpha=0.45)
        axes[1, k].set_title(f"Grad-CAM: P={prob:.1%}", fontsize=10, color=color, pad=6)
        axes[1, k].axis("off")

    gcam.remove()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()


# 5. EKSPORT NAJLEPSZEGO FOLDA DO ONNX

class DeployModel(nn.Module):
    "Wrapper ONNX z wejsciem RGB 0-255 (N, 3, 256, 256), opcjonalnym resize i wyjsciem (N, 2) pod argmax."

    def __init__(self, classifier: nn.Module, img_size: int = 256, threshold: float = 0.5):
        super().__init__()
        self.classifier = classifier
        self.img_size = img_size
        self.register_buffer("threshold", torch.tensor(float(threshold), dtype=torch.float32))
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 255.0
        if self.img_size != 256:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear")
        x = (x - self.mean) / self.std
        prob = torch.sigmoid(self.classifier(x))
        return torch.stack([self.threshold - prob, prob - self.threshold], dim=-1)


def export_onnx(cfg: dict, fold_idx: int = 5, threshold: float = 0.5) -> None:
    ckpt_path = os.path.join(cfg["outputs"]["checkpoint_dir"], f"fold{fold_idx}_efficientnet_b0.ckpt")
    classifier = EfficientNetWoolClassifier.load_from_checkpoint(ckpt_path, map_location="cpu").eval()
    deploy = DeployModel(classifier, img_size=cfg["data"]["img_size"], threshold=threshold).eval()

    output_path = cfg["outputs"]["onnx_path"]
    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    torch.onnx.export(
        deploy,
        torch.zeros(1, 3, 256, 256, dtype=torch.float32),
        output_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
        opset_version=14,
    )
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"ONNX zapisany: {output_path} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--gradcam", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--fold", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    cfg = load_config(args.config)
    L.seed_everything(cfg["seed"], workers=True)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    best_fold = args.fold
    if args.train:
        best_fold = train_cv(cfg)["best_fold_index"]
    if args.gradcam:
        generate_gradcam_panel(cfg, fold_idx=best_fold, threshold=args.threshold)
    if args.export:
        export_onnx(cfg, fold_idx=best_fold, threshold=args.threshold)


if __name__ == "__main__":
    main()
