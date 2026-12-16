#!/usr/bin/env python3
"""Pilih ambang fallback dari set dev: pertanyaan yang bisa dijawab vs di luar topik.

Skor keyakinan = skor teratas setelah rerank (atau skor dense kalau tanpa rerank).
Ambang dipilih dengan indeks Youden (TPR + TNR - 1) dan hasilnya disimpan ke
reports/ambang.json. Ambang ini dipilih di set dev; di set uji hanya dipakai.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.rag import Konfigurasi, RAG, perluas_istilah
from src.retrieval import Retriever

RERANKER = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "none" else None


def main():
    dev = pd.read_json(ROOT / "data" / "eval" / "dev_set.jsonl", lines=True)
    r = Retriever()
    import os
    BM25 = os.environ.get("BM25", "0") == "1"
    cfg = Konfigurasi(reranker=RERANKER, sumber_skor="rerank" if RERANKER else "dense", gunakan_bm25=BM25)
    rag = RAG(r, cfg)
    skor = np.array([rag.cari(perluas_istilah(q))[1] for q in dev["pertanyaan"]])   # jalur yang sama dengan RAG.jawab
    y = dev["dapat_dijawab"].to_numpy().astype(int)
    auc = roc_auc_score(y, skor)
    # calon ambang = titik tengah antar skor yang berdekatan. Kalau banyak yang sama-sama
    # terbaik (pemisahan sempurna), ambil titik tengah rentangnya supaya tidak mepet ke satu sisi.
    u = np.unique(skor)
    calon = (u[:-1] + u[1:]) / 2
    youden = np.array([(skor[y == 1] >= t).mean() + (skor[y == 0] < t).mean() - 1 for t in calon])
    j = float(youden.max())
    t = float(np.median(calon[youden >= j - 1e-12]))
    out = {"reranker": RERANKER, "auc": round(float(auc), 4), "ambang": round(t, 4), "youden": round(j, 4),
           "tpr_dapat_dijawab": round(float((skor[y == 1] >= t).mean()), 4),
           "tnr_di_luar_topik": round(float((skor[y == 0] < t).mean()), 4),
           "skor_dapat_dijawab": {"min": round(float(skor[y == 1].min()), 3), "median": round(float(np.median(skor[y == 1])), 3)},
           "skor_di_luar_topik": {"median": round(float(np.median(skor[y == 0])), 3), "max": round(float(skor[y == 0].max()), 3)}}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    (ROOT / "reports" / ("ambang_hybrid.json" if BM25 else "ambang.json")).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
