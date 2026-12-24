# EcoSort backend (FastAPI)

API opsional yang menjalankan model ONNX yang sama dengan aplikasi web (`space/`). Aplikasi web bekerja tanpa backend ini (inferensi di browser). Backend dipakai bila:

- klien lain (aplikasi, skrip) butuh API, atau
- perangkat pengguna terlalu lemah untuk menjalankan model di browser.

Status: kode, uji, dan container sudah diverifikasi **secara lokal**. **Belum di-deploy ke hosting mana pun.**

## Endpoint

| Metode | Path | Fungsi |
|---|---|---|
| GET | `/api/health` | Cek hidup dan apakah model termuat |
| GET | `/api/model-info` | Versi model, threshold, kelas, pemetaan bin |
| POST | `/api/predict` | Multipart, field `image`. Mengembalikan label, confidence, bin, 3 teratas |
| GET | `/docs` | Dokumentasi Swagger interaktif |

Respons `/api/predict` (sama dengan hasil mode perangkat, ditambah `"source": "server"`):

```json
{
  "label": "kardus", "confidence": 0.8971, "uncertain": false,
  "bin": { "id": "kardus", "name": "Kardus", "color": "#8A5A2B" },
  "top3": [{ "label": "kardus", "confidence": 0.8971 }, ...],
  "model_version": "v1.0", "latency_ms": 27, "source": "server"
}
```

Jika `uncertain` bernilai `true`, `bin` bernilai `null`.

Galat: `400` (bukan gambar atau tidak terbaca), `413` (lebih dari batas ukuran), `422` (field `image` tidak ada), `503` (model belum tersedia). Pesan berbahasa Indonesia.

## Jaminan kesesuaian dengan training

Preprocessing di `app/inference.py` identik dengan training: koreksi orientasi EXIF, potong persegi dari tengah, resize 224x224 bilinear (PIL), normalisasi ImageNet. Uji `test_cocok_dengan_pipeline_training` membandingkan keluaran API dengan logit dari pipeline training pada 24 gambar test (selisih probabilitas 0,0 pada versi yang benar; preprocessing yang diregangkan menyimpang hingga 0,26 sehingga uji ini akan gagal).

## Menjalankan lokal

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt     # Linux/macOS: .venv/bin/pip
.venv/Scripts/python -m pytest -q                      # 11 uji
.venv/Scripts/python -m uvicorn app.main:app --port 8000
```

Model dicari berurutan di: `$MODEL_DIR`, `./model`, lalu `../../space/model` (jadi saat pengembangan lokal tidak perlu menyalin apa pun).

## Container

```bash
bash scripts/sync-model.sh                 # salin model.onnx dan manifest.json dari space/model ke ./model
docker build -t ecosort-api .
docker run --rm -p 8000:8000 ecosort-api
```

Diverifikasi: image sekitar 530 MB, berjalan sebagai user non-root, health check `healthy`, mengikuti `$PORT` jika diisi oleh platform hosting.

## Konfigurasi (variabel lingkungan)

| Variabel | Bawaan | Fungsi |
|---|---|---|
| `PORT` | `8000` | Port (diisi otomatis oleh banyak platform) |
| `MODEL_DIR` | (cari otomatis) | Folder berisi `model.onnx` dan `manifest.json` |
| `ALLOW_ORIGINS` | Space `grx114-ecosort`, localhost | Daftar origin yang boleh memanggil API dari browser, dipisah koma |
| `MAX_UPLOAD_BYTES` | `5242880` | Batas ukuran unggahan |
| `ORT_THREADS` | `2` | Jumlah thread inferensi |

## Hubungan dengan aplikasi web

Di `space/config.js`, isi `API_BASE` dengan alamat backend untuk mengaktifkan mode server. Bawaannya kosong: foto diproses di perangkat dan tidak dikirim ke mana pun. Saat diaktifkan, aplikasi memberi tahu pengguna bahwa foto dikirim ke server, dan bila server gagal atau lebih lambat dari `API_TIMEOUT_MS` (8 detik), aplikasi otomatis memakai model di perangkat.

## Deploy: pilihan dan catatan

Space Docker di Hugging Face pada CPU gratis membutuhkan langganan PRO (percobaan membuatnya ditolak dengan galat 402). Alternatif yang perlu dicek kebijakannya sebelum dipilih, karena paket gratis berubah-ubah:

- **Hugging Face Space Docker** dengan PRO: paling sederhana, satu ekosistem, cukup `docker` Space dan push folder ini.
- **Layanan container dengan paket gratis** (misalnya Render, Cloud Run, Koyeb): umumnya mematikan instance saat sepi sehingga permintaan pertama lambat (cold start), dan sebagian meminta kartu pembayaran.
- **Menjalankan sendiri** (VPS atau mesin lokal) dengan `docker run`.

Hal yang wajib diperhatikan sebelum membuka API ke publik: tidak ada autentikasi dan tidak ada pembatasan laju (rate limit). Batas ukuran unggahan dan batas piksel gambar sudah ada, tetapi penyalahgunaan volume belum ditangani.
