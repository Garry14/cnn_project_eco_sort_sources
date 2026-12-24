"""Ekspor model terbaik ke ONNX, verifikasi terhadap PyTorch, dan simpan data uji kecocokan.

Jalankan: python 03_export_onnx.py --ckpt ../../artifacts/best.pt --data ../../data/raw/dataset-resized \
          --model-dir ../../space/model
Keluaran: model.onnx di --model-dir, dan results/parity.json (logit Python untuk sampel test,
untuk dibandingkan dengan hasil browser/JS).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

CLASSES = ["kaca", "kertas", "kardus", "plastik", "logam", "residu"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--splits", default=str(Path(__file__).parent / "splits.csv"))
    ap.add_argument("--parity-n", type=int, default=24)
    ap.add_argument("--model-version", default="v1.0")
    a = ap.parse_args()

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASSES))
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()

    out = Path(a.model_dir); out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    print("tersimpan:", onnx_path, f"{onnx_path.stat().st_size / 1e6:.1f} MB")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    tf = T.Compose([T.Lambda(lambda im: T.functional.center_crop(im, min(im.size))),
                    T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])
    rows = [r for r in csv.DictReader(open(a.splits, encoding="utf-8")) if r["split"] == "test"]
    rng = np.random.RandomState(0)
    pick = rng.choice(len(rows), size=min(a.parity_n, len(rows)), replace=False)

    worst, agree, parity = 0.0, 0, []
    for i in pick:
        r = rows[i]
        x = tf(Image.open(Path(a.data) / r["path"]).convert("RGB"))[None]
        with torch.no_grad():
            lt = model(x).numpy()[0]
        lo = sess.run(None, {"input": x.numpy()})[0][0]
        worst = max(worst, float(np.abs(lt - lo).max()))
        agree += int(lt.argmax() == lo.argmax())
        parity.append({"path": r["path"], "class": r["class"], "logits": [float(v) for v in lo]})
    print(f"PyTorch vs ONNX: selisih logit maks = {worst:.2e}, argmax sama {agree}/{len(pick)}")
    assert worst < 1e-3 and agree == len(pick), "ONNX tidak cocok dengan PyTorch"

    res = Path(__file__).parent / "results"; res.mkdir(exist_ok=True)
    th_file = res / "threshold.json"
    mf_path = out / "manifest.json"
    if th_file.exists() and mf_path.exists():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        mf["threshold"] = json.loads(th_file.read_text(encoding="utf-8"))["chosen_from_val"]["threshold"]
        mf["model_version"] = a.model_version
        mf_path.write_text(json.dumps(mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("manifest diperbarui:", mf["model_version"], "threshold", mf["threshold"])
    (res / "parity.json").write_text(json.dumps(parity, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

