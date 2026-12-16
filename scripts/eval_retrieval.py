#!/usr/bin/env python3
"""Bandingkan strategi retrieval di set dev: Hit@k dan MRR."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.retrieval import Retriever

DENSE = ["sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "intfloat/multilingual-e5-base"]
KS = (1, 3, 5, 10)


def skor(rank_ids, gold):
    """Posisi (1-based) gold pertama yang ketemu, atau None."""
    for p, c in enumerate(rank_ids, start=1):
        if c in gold:
            return p
    return None


def ringkas(posisi):
    n = len(posisi)
    out = {f"Hit@{k}": round(sum(1 for p in posisi if p and p <= k) / n, 3) for k in KS}
    out["MRR"] = round(sum(1 / p for p in posisi if p) / n, 3)
    return out


def main():
    dev = pd.read_json(ROOT / "data" / "eval" / "dev_set.jsonl", lines=True)
    dev = dev[dev["dapat_dijawab"]].reset_index(drop=True)
    r = Retriever()
    ids = r.ids
    hasil, detail = {}, {}

    def jalankan(nama, fn):
        t0 = time.time()
        pos = []
        for q, gold in zip(dev["pertanyaan"], dev["gold_ids"]):
            pos.append(skor([ids[i] for i in fn(q)], set(gold)))
        hasil[nama] = {**ringkas(pos), "ms/soal": round((time.time() - t0) * 1000 / len(dev), 1)}
        detail[nama] = pos
        print(f"{nama:46}", hasil[nama], flush=True)

    jalankan("bm25", lambda q: [i for i, _ in r.cari_bm25(q)])
    for m in DENSE:
        kecil = m.split("/")[-1]
        jalankan(f"dense {kecil}", lambda q, m=m: [i for i, _ in r.cari_dense(q, m)])
        jalankan(f"hybrid (rrf) {kecil}", lambda q, m=m: r.cari_hybrid(q, m))
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    pd.DataFrame(hasil).T.to_csv(out / "retrieval_dev.csv")
    json.dump({k: [p for p in v] for k, v in detail.items()}, open(out / "retrieval_dev_detail.json", "w"))


if __name__ == "__main__":
    main()
