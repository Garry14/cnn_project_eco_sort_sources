#!/usr/bin/env bash
# Salin model dan manifest terbaru dari Space ke backend (sumber kebenaran: space/model).
# Jalankan dari folder backend setelah mengekspor model baru, sebelum docker build.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../../../space/model" && pwd)"
mkdir -p model
cp "$SRC/model.onnx" "$SRC/manifest.json" model/
echo "disalin dari $SRC:"; ls -la model
