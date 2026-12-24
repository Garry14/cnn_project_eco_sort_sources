"""Uji API EcoSort. Jalankan dari folder backend: pytest -q

Uji kecocokan memakai sources/training/results/parity.json (logit dari pipeline training PyTorch)
dan gambar di data/raw. Jika data tidak ada, uji itu dilewati.
"""
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main as app_main

ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / "sources" / "training" / "results" / "parity.json"
IMAGES = ROOT / "data" / "raw" / "dataset-resized"

client = TestClient(app_main.app)


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def jpeg_bytes(color=(120, 120, 120), size=(320, 240)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_model_info_sesuai_manifest():
    r = client.get("/api/model-info").json()
    mf = app_main.engine.manifest
    assert r["classes"] == mf["classes"] == ["kaca", "kertas", "kardus", "plastik", "logam", "residu"]
    assert r["threshold"] == mf["threshold"]
    assert set(r["bins"]) == set(mf["classes"])


def test_predict_bentuk_respons():
    r = client.post("/api/predict", files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()
    assert set(d) == {"label", "confidence", "uncertain", "bin", "top3", "model_version", "latency_ms", "source"}
    assert d["source"] == "server" and len(d["top3"]) == 3
    assert (d["bin"] is None) == d["uncertain"]
    assert d["top3"][0]["confidence"] >= d["top3"][1]["confidence"] >= d["top3"][2]["confidence"]


def test_bukan_gambar_content_type():
    r = client.post("/api/predict", files={"image": ("a.txt", b"halo", "text/plain")})
    assert r.status_code == 400


def test_isi_bukan_gambar():
    r = client.post("/api/predict", files={"image": ("a.jpg", b"halo bukan gambar", "image/jpeg")})
    assert r.status_code == 400


def test_terlalu_besar():
    big = b"\0" * (app_main.MAX_BYTES + 10)
    r = client.post("/api/predict", files={"image": ("a.jpg", big, "image/jpeg")})
    assert r.status_code == 413


def test_tanpa_field_image():
    assert client.post("/api/predict").status_code == 422


def test_model_belum_ada_membalas_503(monkeypatch):
    monkeypatch.setattr(app_main.engine, "session", None)
    r = client.post("/api/predict", files={"image": ("a.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 503
    assert client.get("/api/health").json()["model_loaded"] is False


def test_cors_origin_diizinkan_dan_ditolak():
    ok = client.options("/api/predict", headers={
        "Origin": "https://grx114-ecosort.static.hf.space", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "https://grx114-ecosort.static.hf.space"
    bad = client.options("/api/predict", headers={
        "Origin": "https://situs-lain.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_orientasi_exif_diterapkan():
    """Foto ponsel sering menyimpan rotasi di EXIF; hasil harus sama dengan gambar yang sudah diputar."""
    base = Image.fromarray(np.random.RandomState(0).randint(0, 255, (240, 320, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6  # putar 90 derajat searah jarum jam saat ditampilkan
    tagged, plain = io.BytesIO(), io.BytesIO()
    base.save(tagged, "PNG", exif=exif)
    base.transpose(Image.Transpose.ROTATE_270).save(plain, "PNG")
    a = app_main.engine.preprocess(tagged.getvalue())
    b = app_main.engine.preprocess(plain.getvalue())
    assert np.allclose(a, b, atol=1e-6)


@pytest.mark.skipif(not (PARITY.exists() and IMAGES.exists()), reason="data/hasil training tidak tersedia")
def test_cocok_dengan_pipeline_training():
    items = json.loads(PARITY.read_text(encoding="utf-8"))
    assert len(items) >= 20
    for it in items:
        raw = (IMAGES / it["path"]).read_bytes()
        d = client.post("/api/predict", files={"image": ("x.jpg", raw, "image/jpeg")}).json()
        probs = softmax(it["logits"])
        classes = app_main.engine.manifest["classes"]
        want = sorted(range(6), key=lambda i: -probs[i])[:3]
        assert d["label"] == classes[want[0]], it["path"]
        for got, i in zip(d["top3"], want):
            assert got["label"] == classes[i]
            assert abs(got["confidence"] - probs[i]) < 2e-3, (it["path"], got, probs[i])
