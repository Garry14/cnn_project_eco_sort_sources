"""EcoSort API (FastAPI). Menjalankan model ONNX yang sama dengan frontend."""
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .inference import Engine, ImageError

BACKEND_ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))


def find_model_dir() -> Path:
    """MODEL_DIR, lalu ./model (hasil sync-model), lalu ../../space/model (pengembangan lokal)."""
    candidates = []
    if os.getenv("MODEL_DIR"):
        candidates.append(Path(os.environ["MODEL_DIR"]))
    candidates += [BACKEND_ROOT / "model", BACKEND_ROOT.parent.parent / "space" / "model"]
    for c in candidates:
        if (c / "manifest.json").exists():
            return c
    raise RuntimeError("manifest.json tidak ditemukan. Jalankan scripts/sync-model.sh atau set MODEL_DIR.")


engine = Engine(find_model_dir(), threads=int(os.getenv("ORT_THREADS", "2")))

app = FastAPI(title="EcoSort API", version=engine.manifest["model_version"])

# Origin yang boleh memanggil API dari browser. Bisa diganti lewat ALLOW_ORIGINS (pisahkan koma).
origins = [
    o.strip()
    for o in os.getenv(
        "ALLOW_ORIGINS",
        "https://grx114-ecosort.static.hf.space,https://huggingface.co,http://localhost:7860,http://localhost:7870",
    ).split(",")
    if o.strip()
]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": engine.ready}


@app.get("/api/model-info")
def model_info():
    mf = engine.manifest
    return {
        "model_version": mf["model_version"],
        "threshold": mf["threshold"],
        "input_size": mf["input_size"],
        "classes": mf["classes"],
        "bins": mf["bins"],
        "model_loaded": engine.ready,
    }


@app.post("/api/predict")
def predict(image: UploadFile = File(...)):
    # `def` (bukan `async def`): inferensi memblokir, jadi dijalankan di threadpool FastAPI.
    if not engine.ready:
        raise HTTPException(503, "Model belum tersedia di server.")
    if not (image.content_type or "").startswith("image/"):
        raise HTTPException(400, "File harus berupa gambar.")
    raw = image.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"Ukuran foto terlalu besar (maksimal {MAX_BYTES // (1024 * 1024)} MB).")
    try:
        return engine.predict(raw)
    except ImageError:
        raise HTTPException(400, "File tidak bisa dibaca sebagai gambar.")
