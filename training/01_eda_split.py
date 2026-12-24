"""EDA dan split data TrashNet untuk EcoSort v1.

Jalankan: python 01_eda_split.py <folder dataset-resized> <folder keluaran>
Keluaran: splits.csv (path relatif, kelas, split) dan eda-report.md.
Hanya memakai PIL dan numpy supaya bisa jalan tanpa PyTorch.
"""
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 42
RATIOS = (0.70, 0.15, 0.15)  # train / val / test
# Kelas TrashNet -> kelas EcoSort (urutan sama dengan model/manifest.json)
CLASS_MAP = {
    "glass": "kaca",
    "paper": "kertas",
    "cardboard": "kardus",
    "plastic": "plastik",
    "metal": "logam",
    "trash": "residu",
}
ORDER = ["kaca", "kertas", "kardus", "plastik", "logam", "residu"]


def main(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = defaultdict(list)
    for src_cls, new_cls in CLASS_MAP.items():
        files[new_cls] = sorted((src / src_cls).glob("*.jpg"))

    # --- statistik per gambar
    sizes = Counter()
    hashes = defaultdict(list)
    corner_means = defaultdict(list)  # kecerahan rata-rata empat sudut (indikasi latar)
    brightness = defaultdict(list)
    for cls in ORDER:
        for p in files[cls]:
            raw = p.read_bytes()
            hashes[hashlib.md5(raw).hexdigest()].append((cls, p.name))
            with Image.open(p) as im:
                im = im.convert("RGB")
                sizes[im.size] += 1
                a = np.asarray(im, dtype=np.float32)
            h, w = a.shape[:2]
            k = 24
            corners = np.concatenate(
                [a[:k, :k].reshape(-1, 3), a[:k, -k:].reshape(-1, 3),
                 a[-k:, :k].reshape(-1, 3), a[-k:, -k:].reshape(-1, 3)]
            )
            corner_means[cls].append(float(corners.mean()))
            brightness[cls].append(float(a.mean()))

    dups = {h: v for h, v in hashes.items() if len(v) > 1}

    # Gambar identik di kelas berbeda = label bertentangan: keluarkan semua anggotanya.
    excluded = {(c, n) for v in dups.values() if len({c for c, _ in v}) > 1 for c, n in v}

    # --- split stratified, deterministik
    rng = random.Random(SEED)
    rows = []
    split_counts = defaultdict(Counter)
    for cls in ORDER:
        items = [p for p in files[cls] if (cls, p.name) not in excluded]
        rng.shuffle(items)
        n = len(items)
        n_train = round(n * RATIOS[0])
        n_val = round(n * RATIOS[1])
        parts = {
            "train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:],
        }
        for split, ps in parts.items():
            for p in ps:
                rows.append((f"{p.parent.name}/{p.name}", cls, split))
                split_counts[cls][split] += 1

    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["path", "class", "split"])
        wr.writerows(rows)

    # --- laporan
    total_raw = sum(len(v) for v in files.values())
    total = total_raw - len(excluded)
    lines = ["# Laporan EDA TrashNet (v1)", "",
             f"Seed split: {SEED}. Rasio train/val/test: 70/15/15, stratified per kelas.", "",
             f"Total gambar mentah: {total_raw}. Dikeluarkan karena duplikat lintas kelas: {len(excluded)}. "
             f"Dipakai: **{total}**", "",
             "## Distribusi kelas", "",
             "| Kelas | Total | Train | Val | Test | Porsi |", "|---|---|---|---|---|---|"]
    for cls in ORDER:
        c = split_counts[cls]
        n = sum(split_counts[cls].values())
        lines.append(f"| {cls} | {n} | {c['train']} | {c['val']} | {c['test']} | {n / total:.1%} |")
    biggest, smallest = max(sum(c.values()) for c in split_counts.values()), min(sum(c.values()) for c in split_counts.values())
    lines += ["", f"Rasio kelas terbesar terhadap terkecil: **{biggest / smallest:.1f}x** "
              f"(kelas `residu` paling sedikit; perlu class weight atau sampling seimbang).", "",
              "## Ukuran gambar", ""]
    for (w, h), n in sizes.most_common():
        lines.append(f"- {w}x{h}: {n} gambar")
    lines += ["", "## Duplikat (hash byte identik)", ""]
    if dups:
        cross = sum(1 for v in dups.values() if len({c for c, _ in v}) > 1)
        lines.append(f"Kelompok duplikat: {len(dups)} (lintas kelas: {cross}). Semua anggota kelompok lintas kelas dikeluarkan dari split.")
        for v in list(dups.values())[:10]:
            lines.append(f"- {v}")
    else:
        lines.append("Tidak ada duplikat byte-identik.")
    lines += ["", "## Indikasi latar (domain gap)", "",
              "Kecerahan rata-rata (0-255) pada empat sudut 24x24 piksel. Nilai tinggi dan seragam "
              "berarti latar putih/terang; foto kamera nyata biasanya jauh lebih beragam.", "",
              "| Kelas | Sudut rata-rata | Sudut min | Sudut maks | Kecerahan gambar |", "|---|---|---|---|---|"]
    for cls in ORDER:
        cm = np.array(corner_means[cls])
        lines.append(f"| {cls} | {cm.mean():.0f} | {cm.min():.0f} | {cm.max():.0f} | {np.mean(brightness[cls]):.0f} |")
    (out / "eda-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
