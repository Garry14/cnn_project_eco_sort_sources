# Laporan EDA TrashNet (v1)

Seed split: 42. Rasio train/val/test: 70/15/15, stratified per kelas.

Total gambar mentah: 2527. Dikeluarkan karena duplikat lintas kelas: 6. Dipakai: **2521**

## Distribusi kelas

| Kelas | Total | Train | Val | Test | Porsi |
|---|---|---|---|---|---|
| kaca | 498 | 349 | 75 | 74 | 19.8% |
| kertas | 594 | 416 | 89 | 89 | 23.6% |
| kardus | 403 | 282 | 60 | 61 | 16.0% |
| plastik | 480 | 336 | 72 | 72 | 19.0% |
| logam | 409 | 286 | 61 | 62 | 16.2% |
| residu | 137 | 96 | 21 | 20 | 5.4% |

Rasio kelas terbesar terhadap terkecil: **4.3x** (kelas `residu` paling sedikit; perlu class weight atau sampling seimbang).

## Ukuran gambar

- 512x384: 2527 gambar

## Duplikat (hash byte identik)

Kelompok duplikat: 3 (lintas kelas: 3). Semua anggota kelompok lintas kelas dikeluarkan dari split.
- [('kaca', 'glass115.jpg'), ('logam', 'metal91.jpg')]
- [('kaca', 'glass176.jpg'), ('plastik', 'plastic152.jpg')]
- [('kaca', 'glass389.jpg'), ('plastik', 'plastic332.jpg')]

## Indikasi latar (domain gap)

Kecerahan rata-rata (0-255) pada empat sudut 24x24 piksel. Nilai tinggi dan seragam berarti latar putih/terang; foto kamera nyata biasanya jauh lebih beragam.

| Kelas | Sudut rata-rata | Sudut min | Sudut maks | Kecerahan gambar |
|---|---|---|---|---|
| kaca | 186 | 128 | 252 | 170 |
| kertas | 188 | 103 | 231 | 164 |
| kardus | 160 | 66 | 255 | 149 |
| plastik | 183 | 90 | 236 | 170 |
| logam | 183 | 90 | 252 | 158 |
| residu | 174 | 86 | 245 | 165 |
