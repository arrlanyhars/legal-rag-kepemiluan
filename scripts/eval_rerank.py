#!/usr/bin/env python3
"""Bandingkan rerank (cross-encoder) di atas kandidat dense e5 dan hybrid e5."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from scripts.eval_retrieval import ringkas, skor
from src.retrieval import Retriever

E5 = "intfloat/multilingual-e5-base"
RERANKER = sys.argv[1:] or ["cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "BAAI/bge-reranker-v2-m3"]
N_KAND = 30


def main():
    dev = pd.read_json(ROOT / "data" / "eval" / "dev_set.jsonl", lines=True)
    dev = dev[dev["dapat_dijawab"]].reset_index(drop=True)
    r = Retriever()
    ids = r.ids
    hasil = {}
    kand = {"dense": lambda q: [i for i, _ in r.cari_dense(q, E5, N_KAND)],
            "hybrid": lambda q: r.cari_hybrid(q, E5, N_KAND)}
    cache = {k: [f(q) for q in dev["pertanyaan"]] for k, f in kand.items()}
    for nama in RERANKER:
        for k in kand:
            t0, pos = time.time(), []
            for q, gold, c in zip(dev["pertanyaan"], dev["gold_ids"], cache[k]):
                urut = [i for i, _ in r.rerank(q, c, nama)]
                pos.append(skor([ids[i] for i in urut], set(gold)))
            kecil = nama.split("/")[-1]
            hasil[f"{k} e5 -> rerank {kecil}"] = {**ringkas(pos), "ms/soal": round((time.time() - t0) * 1000 / len(dev), 1)}
            print(f"{k} e5 -> rerank {kecil:34}", hasil[f'{k} e5 -> rerank {kecil}'], flush=True)
    pd.DataFrame(hasil).T.to_csv(ROOT / "reports" / "rerank_dev.csv")
    print("selesai")


if __name__ == "__main__":
    main()
