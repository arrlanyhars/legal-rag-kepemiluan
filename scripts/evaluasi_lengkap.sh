#!/usr/bin/env bash
# Menjalankan seluruh rantai evaluasi dari data mentah sampai laporan. Embedding dihitung ulang
# kalau berkas data/processed/emb_*.npy tidak ada (sekitar 5 menit di MacBook Pro RAM 64 GB).
#
#   bash scripts/evaluasi_lengkap.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
M=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
echo "[1/8] chunk";               $PY -W ignore src/chunking.py | head -2
echo "[2/8] sampel dan set dev";  $PY -W ignore src/sampling.py | head -3; $PY -W ignore scripts/buat_set_dev.py
echo "[3/8] perbandingan retrieval";  $PY -W ignore scripts/eval_retrieval.py 2>&1 | grep -v "Loading\|Redirects\|unauthenticated"
echo "[4/8] perbandingan rerank";     $PY -W ignore scripts/eval_rerank.py $M 2>&1 | grep -v "Loading\|Redirects\|unauthenticated"
echo "[5/8] kalibrasi ambang (final: dense + rerank)"; $PY -W ignore scripts/kalibrasi_ambang.py $M 2>&1 | grep -E '"(auc|ambang|tpr_dapat_dijawab|tnr_di_luar_topik)"'
echo "[6/8] evaluasi end-to-end set dev";  $PY -W ignore scripts/eval_pipeline.py dev 2>&1 | grep -E '"(Hit@1|Hit@3|akurasi_sitasi|akurasi_sitasi_dengan_pasal_kembar|fallback_keliru_pada_yang_dapat_dijawab|fallback_benar_di_luar_topik)"' | head -6
echo "[7/8] ablasi: hybrid (dense + BM25) + rerank"
BM25=1 $PY -W ignore scripts/kalibrasi_ambang.py $M >/dev/null 2>&1
BM25=1 $PY -W ignore scripts/eval_pipeline.py dev 2>&1 | grep -E '"(Hit@1|Hit@3|akurasi_sitasi)"' | head -3
echo "[8/8] selesai. Hasil di reports/"
