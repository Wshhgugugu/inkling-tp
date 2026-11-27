#!/bin/sh
# clang syntax check of the whole extension (sm_75), no CUDA SDK needed: sh tools/cudachk/run.sh (from the repo root)
set -e
OUT="${TMPDIR:-/tmp}/cudachk_out"
mkdir -p "$OUT"
python3 tools/cudachk/check.py . "$OUT"
SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
/Library/Developer/CommandLineTools/usr/bin/clang++ -isysroot "$SDK" -x cuda --cuda-gpu-arch=sm_75 -nocudainc \
    -nocudalib -fsyntax-only -Itools/cudachk/stub -std=c++17 "$OUT/ext.cu" 2>&1 | grep -E "error|warning" -A 3 || true
echo "syntax check done"
