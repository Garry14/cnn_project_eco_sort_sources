"""Training MobileNetV2 (transfer learning) untuk EcoSort v1.

Jalankan: python 02_train.py --data ../../data/raw/dataset-resized --out ../../artifacts
Tahap 1: backbone dibekukan, latih kepala klasifikasi.
Tahap 2: buka blok akhir backbone, fine-tuning dengan LR kecil.
Model terbaik dipilih dari macro-F1 validasi. Test set dipakai SEKALI di akhir.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

CLASSES = ["kaca", "kertas", "kardus", "plastik", "logam", "residu"]  # urutan = manifest.json
SEED = 42
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SIZE = 224


class Trash(Dataset):
    def __init__(self, root, rows, tf):
        self.root, self.rows, self.tf = Path(root), rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(self.root / r["path"]).convert("RGB")
        return self.tf(img), CLASSES.index(r["class"])


def center_square(im):
    # Potong persegi dari tengah. Sama dengan preprocessing di browser (ecosort.js),
    # sehingga frame kamera portrait/landscape tidak teregang berbeda dari data training.
    return T.functional.center_crop(im, min(im.size))


def transforms():
    train = T.Compose([
        T.Lambda(center_square),
        T.Resize((SIZE, SIZE)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(25),
        T.RandomResizedCrop(SIZE, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
        T.RandomGrayscale(0.05),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    evalt = T.Compose([T.Lambda(center_square), T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, evalt


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(dev)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


@torch.no_grad()
def probs_of(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(dev)).float(), 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def pick_threshold(y, p, min_acc=0.95):
    """Pilih threshold terendah yang membuat akurasi prediksi yang DITERIMA >= min_acc
    (cakupan setinggi mungkin). Hanya dari data validasi."""
    conf, pred = p.max(1), p.argmax(1)
    table = []
    for th in np.round(np.arange(0.30, 0.951, 0.05), 2):
        m = conf >= th
        cov = float(m.mean())
        acc = float((pred[m] == y[m]).mean()) if m.any() else 0.0
        table.append({"threshold": float(th), "coverage": cov, "accepted_accuracy": acc})
    ok = [r for r in table if r["accepted_accuracy"] >= min_acc and r["coverage"] > 0]
    chosen = ok[0] if ok else max(table, key=lambda r: r["accepted_accuracy"])
    return chosen, table


def run_phase(model, params, epochs, lr, loaders, crit, dev, best, out, tag):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        yt, yp = evaluate(model, loaders["val"], dev)
        f1 = f1_score(yt, yp, average="macro")
        acc = float((yt == yp).mean())
        print(f"[{tag}] ep{ep}/{epochs} loss={tot / len(loaders['train'].dataset):.4f} "
              f"val_acc={acc:.4f} val_macroF1={f1:.4f}", flush=True)
        if f1 > best["f1"]:
            best["f1"] = f1
            torch.save(model.state_dict(), out / "best.pt")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    ap.add_argument("--head-epochs", type=int, default=5)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--cw-power", type=float, default=1.0,
                    help="pangkat class weight: 1 = inversus frekuensi penuh, 0.5 = akar, 0 = tanpa bobot")
    ap.add_argument("--unfreeze-from", type=int, default=10, help="indeks blok features pertama yang dibuka")
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--skip-test", action="store_true",
                    help="percobaan: hanya laporkan validasi, JANGAN sentuh test set")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = Path(__file__).parent / "results"; res.mkdir(exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

    rows = list(csv.DictReader(open(a.splits, encoding="utf-8")))
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    tr_tf, ev_tf = transforms()
    mk = lambda s, tf, sh: DataLoader(Trash(a.data, by[s], tf), batch_size=a.bs, shuffle=sh,
                                      num_workers=a.workers, persistent_workers=a.workers > 0)
    loaders = {"train": mk("train", tr_tf, True), "val": mk("val", ev_tf, False), "test": mk("test", ev_tf, False)}

    # Class weight (inversus frekuensi, dinormalkan) untuk kelas residu yang sedikit.
    cnt = np.array([sum(r["class"] == c for r in by["train"]) for c in CLASSES], dtype=np.float32)
    w = torch.tensor((cnt.sum() / (len(CLASSES) * cnt)) ** a.cw_power, dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=a.label_smoothing)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model.to(dev)

    best = {"f1": -1.0}
    for p in model.features.parameters():
        p.requires_grad = False
    run_phase(model, model.classifier.parameters(), a.head_epochs, 1e-3, loaders, crit, dev, best, out, "head")

    for p in model.features[a.unfreeze_from:].parameters():  # blok akhir
        p.requires_grad = True
    params = list(model.features[a.unfreeze_from:].parameters()) + list(model.classifier.parameters())
    run_phase(model, params, a.ft_epochs, 1e-4, loaders, crit, dev, best, out, "finetune")

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    yv0, pv0 = evaluate(model, loaders["val"], dev)
    vrep = classification_report(yv0, pv0, target_names=CLASSES, output_dict=True, digits=4)
    (out / "val_metrics.json").write_text(json.dumps(
        {"args": vars(a), "val_macro_f1": vrep["macro avg"]["f1-score"], "val_accuracy": float((yv0 == pv0).mean()),
         "val_per_class": {c: vrep[c] for c in CLASSES}}, indent=2), encoding="utf-8")
    print("VAL macroF1=%.4f acc=%.4f | residu P=%.3f R=%.3f" % (
        vrep["macro avg"]["f1-score"], float((yv0 == pv0).mean()),
        vrep["residu"]["precision"], vrep["residu"]["recall"]), flush=True)
    if a.skip_test:
        print("--skip-test: test set tidak disentuh.")
        return

    # --- evaluasi akhir pada test (sekali, dengan bobot terbaik berdasarkan val)
    yt, yp = evaluate(model, loaders["test"], dev)
    rep = classification_report(yt, yp, target_names=CLASSES, output_dict=True, digits=4)
    cm = confusion_matrix(yt, yp)
    metrics = {"best_val_macro_f1": best["f1"], "test_accuracy": float((yt == yp).mean()),
               "test_macro_f1": rep["macro avg"]["f1-score"], "per_class": {c: rep[c] for c in CLASSES},
               "confusion_matrix": cm.tolist(), "classes": CLASSES, "seed": a.seed,
               "config": {k: v for k, v in vars(a).items() if k in ("cw_power", "unfreeze_from", "label_smoothing", "head_epochs", "ft_epochs")}}
    (res / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # --- kalibrasi threshold dari VAL, lalu laporkan efeknya di TEST
    yv, pv = probs_of(model, loaders["val"], dev)
    chosen, table = pick_threshold(yv, pv)
    yt2, pt = probs_of(model, loaders["test"], dev)
    m = pt.max(1) >= chosen["threshold"]
    test_at = {"coverage": float(m.mean()),
               "accepted_accuracy": float((pt.argmax(1)[m] == yt2[m]).mean()) if m.any() else 0.0}
    (res / "threshold.json").write_text(json.dumps(
        {"chosen_from_val": chosen, "val_table": table, "test_at_chosen": test_at,
         "rule": "threshold terendah dengan akurasi prediksi diterima >= 0.95 di val"}, indent=2), encoding="utf-8")
    print("threshold dipilih (val):", chosen, "| efek di test:", test_at)
    print(classification_report(yt, yp, target_names=CLASSES, digits=4))
    print("confusion matrix (baris = benar, kolom = prediksi):\n", cm)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(6)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(6)); ax.set_yticklabels(CLASSES)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("Prediksi"); ax.set_ylabel("Sebenarnya"); ax.set_title("Confusion matrix (test)")
        fig.tight_layout(); fig.savefig(res / "confusion_matrix.png", dpi=150)
    except Exception as e:  # plot opsional
        print("plot dilewati:", e)


if __name__ == "__main__":
    main()
