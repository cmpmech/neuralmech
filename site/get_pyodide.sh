#!/bin/bash
# fetches Pyodide (Python and numpy in WebAssembly) into site/pyodide/, so the widgets load nothing from a CDN;
# run once before opening the pages locally (through a server: python3 -m http.server -d site), and in pages.yml
set -e
cd "$(dirname "$0")"
mkdir -p pyodide
for f in pyodide.js pyodide.asm.js pyodide.asm.wasm python_stdlib.zip pyodide-lock.json numpy-2.0.2-cp312-cp312-pyodide_2024_0_wasm32.whl; do
  [ -e pyodide/$f ] || curl -sfL -o pyodide/$f https://cdn.jsdelivr.net/pyodide/v0.27.7/full/$f
done
