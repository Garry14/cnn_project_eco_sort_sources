"""Evaluasi model ONNX pada foto sendiri (uji domain gap).

Susunan folder foto: satu subfolder per kelas, nama sama dengan kelas model.
    foto/
      kaca/ kertas/ kardus/ plastik/ logam/ residu/

Pemakaian:
    python 04_eval_own_photos.py --photos foto --model ../../space/model --out hasil_foto

Preprocessing sama dengan training dan aplikasi: EXIF transpose, center-crop
persegi, resize 224x224 bilinear, normalisasi ImageNet.
"""
import argparse, csv, json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path, size):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((size, size), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--model", required=True, help="folder berisi model.onnx dan manifest.json")
    ap.add_argument("--out", default="hasil_foto")
    a = ap.parse_args()

    model_dir = Path(a.model)
    man = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    classes, thr, size = man["classes"], man["threshold"], man["input_size"]
    sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    rows = []
    for cls in classes:
        d = Path(a.photos) / cls
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() not in EXT:
                continue
            pr = softmax(sess.run(None, {inp: preprocess(p, size)})[0][0])
            order = np.argsort(-pr)
            rows.append({
                "file": f"{cls}/{p.name}", "true": cls,
                "pred": classes[order[0]], "conf": round(float(pr[order[0]]), 4),
                "second": classes[order[1]], "second_conf": round(float(pr[order[1]]), 4),
                "accepted": bool(pr[order[0]] >= thr),
            })
    if not rows:
        raise SystemExit(f"Tidak ada foto di {a.photos}/<kelas>/")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    n = len(rows)
    correct = sum(r["true"] == r["pred"] for r in rows)
    acc_rows = [r for r in rows if r["accepted"]]
    acc_ok = sum(r["true"] == r["pred"] for r in acc_rows)
    idx = {c: i for i, c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), int)
    for r in rows:
        cm[idx[r["true"]], idx[r["pred"]]] += 1

    L = [f"# Hasil uji foto sendiri (model {man['model_version']}, ambang {thr})", "",
         f"- Jumlah foto: {n}",
         f"- Akurasi top-1 (semua foto): {correct}/{n} = {correct/n:.1%}",
         f"- Foto yang diterima (confidence >= {thr}): {len(acc_rows)}/{n} = {len(acc_rows)/n:.1%}",
         f"- Akurasi pada foto yang diterima: "
         + (f"{acc_ok}/{len(acc_rows)} = {acc_ok/len(acc_rows):.1%}" if acc_rows else "-"),
         "", "## Per kelas", "", "| Kelas | Foto | Benar | Recall |", "|---|---|---|---|"]
    for c in classes:
        t = cm[idx[c]].sum()
        if t:
            L.append(f"| {c} | {t} | {cm[idx[c], idx[c]]} | {cm[idx[c], idx[c]]/t:.1%} |")
    L += ["", "## Confusion matrix (baris = kelas asli, kolom = prediksi)", "",
          "| asli \\ prediksi | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for c in classes:
        L.append(f"| {c} | " + " | ".join(str(v) for v in cm[idx[c]]) + " |")
    wrong = [r for r in rows if r["true"] != r["pred"]]
    L += ["", f"## Salah ({len(wrong)})", "", "| File | Asli | Prediksi | Conf | Diterima |", "|---|---|---|---|---|"]
    for r in sorted(wrong, key=lambda r: -r["conf"]):
        L.append(f"| {r['file']} | {r['true']} | {r['pred']} | {r['conf']:.0%} | {'ya' if r['accepted'] else 'tidak'} |")
    (out / "ringkasan.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
