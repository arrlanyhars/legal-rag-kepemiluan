#!/usr/bin/env python3
"""Evaluasi end-to-end alur RAG pada set dev atau uji.

    python scripts/eval_pipeline.py dev
    python scripts/eval_pipeline.py uji          # setelah lembar kerja terisi

Metrik:
  Hit@k         Pasal acuan ada di k sumber teratas (pertanyaan yang bisa dijawab)
  akurasi sitasi  sistem menjawab (tidak fallback) DAN Pasal acuan ada di sumber yang dikutip
  recall jawaban  porsi kata inti jawaban acuan yang muncul di jawaban sistem (perkiraan kasar)
  fallback benar  pertanyaan di luar topik ditolak
  fallback keliru pertanyaan yang bisa dijawab malah ditolak
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.rag import Konfigurasi, RAG
from src.retrieval import Retriever, STOP
from src.sampling import peta_kembar, perluas_gold

SET = sys.argv[1] if len(sys.argv) > 1 else "dev"
MODE = sys.argv[2] if len(sys.argv) > 2 else "ekstraktif"
import os
RERANKER = os.environ.get("RERANKER", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
BM25 = os.environ.get("BM25", "0") == "1"      # default: dense saja (konfigurasi final)
TAG = ("" if "mmarco" in RERANKER else "_" + RERANKER.split("/")[-1]) + ("_hybrid" if BM25 else "")
AMBANG_BERKAS = "ambang_hybrid.json" if BM25 else "ambang.json"


def kata_inti(teks: str) -> set[str]:
    return {t for t in re.findall(r"\w+", teks.lower()) if t not in STOP and len(t) > 2 and not t.isdigit()}


def recall_jawaban(acuan: str, jawaban: str) -> float:
    a = kata_inti(acuan)
    return len(a & kata_inti(jawaban)) / len(a) if a else float("nan")


def persentil(x, p):
    return round(float(np.percentile(x, p)), 1)


def main():
    cfg_ambang = json.loads((ROOT / "reports" / AMBANG_BERKAS).read_text())["ambang"]
    data = pd.read_json(ROOT / "data" / "eval" / f"{SET}_set.jsonl", lines=True)
    r = Retriever()
    rag = RAG(r, Konfigurasi(reranker=RERANKER, ambang=cfg_ambang, top_k=3, gunakan_bm25=BM25))
    gen = None
    if MODE == "llm":
        from src.generator import buat_generator
        gen = buat_generator()
        if gen is None:
            sys.exit("Belum ada LLM: isi GEMINI_API_KEY atau OPENAI_API_KEY di berkas .env")
        rag.generator = gen
    kembar = peta_kembar(r.chunks)
    rag.jawab("pemanasan sistem agar waktu tidak ikut memuat model")       # pemanasan
    baris, waktu = [], {"retrieval": [], "rerank": [], "generasi": [], "total": []}
    for row in data.itertuples():
        h = rag.jawab(row.pertanyaan, mode=MODE)
        if MODE == "llm" and not h.fallback:
            time.sleep(float(os.environ.get("JEDA", "6")))      # batas permintaan per menit di paket gratis
        for k in waktu:
            if k in h.latency_ms:
                waktu[k].append(h.latency_ms[k])
        top = [s["chunk_id"] for s in h.sumber]
        fakta = list(getattr(row, "fakta", []) or [])
        fakta_ok = (any(all(re.search(p, s["teks"], re.I) for p in fakta) for s in h.sumber[:3])
                    if fakta and not h.fallback else (False if fakta else np.nan))
        gold = set(row.gold_ids)
        gold_k = perluas_gold(row.gold_ids, kembar)          # Pasal kembar (isi sama, nomor rujukan beda) juga benar
        baris.append({"id": row.id, "pertanyaan": row.pertanyaan, "dapat_dijawab": row.dapat_dijawab, "asal": getattr(row, "asal", ""),
                      "fallback": h.fallback, "keyakinan": round(h.keyakinan, 3),
                      "hit1": bool(top[:1] and top[0] in gold), "hit3": bool(set(top[:3]) & gold),
                      "sitasi_benar": bool((not h.fallback) and (set(top[:3]) & gold)),
                      "sitasi_benar_kembar": bool((not h.fallback) and (set(top[:3]) & gold_k)),
                      "llm_ditolak": bool(h.ditolak_llm), "llm_alasan": h.ditolak_llm, "fakta_top3": fakta_ok,
                      "recall_jawaban": recall_jawaban(row.jawaban_acuan, h.jawaban) if row.dapat_dijawab and not h.fallback else np.nan,
                      "sumber_teratas": top[0] if top else None, "jawaban": h.jawaban})
    d = pd.DataFrame(baris)
    jwb, luar = d[d["dapat_dijawab"]], d[~d["dapat_dijawab"]]
    ringkas = {
        "set": SET, "mode": MODE, "n_dapat_dijawab": len(jwb), "n_di_luar_topik": len(luar),
        "Hit@1": round(jwb["hit1"].mean(), 3), "Hit@3": round(jwb["hit3"].mean(), 3),
        "akurasi_sitasi": round(jwb["sitasi_benar"].mean(), 3),
        "akurasi_sitasi_dengan_pasal_kembar": round(jwb["sitasi_benar_kembar"].mean(), 3),
        "jawaban_llm_dibuang_pemeriksaan": round(float(d["llm_ditolak"].mean()), 3) if MODE == "llm" else None,
        "galat_api": int(d["llm_alasan"].str.startswith("galat").sum()) if MODE == "llm" else None,
        "model_llm": getattr(gen, "nama", None),
        "recall_jawaban_rata2": round(float(jwb["recall_jawaban"].mean()), 3),
        "fallback_benar_di_luar_topik": round(float(luar["fallback"].mean()), 3) if len(luar) else None,
        "fallback_keliru_pada_yang_dapat_dijawab": round(float(jwb["fallback"].mean()), 3),
        "latency_ms": {k: {"p50": persentil(v, 50), "p95": persentil(v, 95)} for k, v in waktu.items() if v},
        "ambang": cfg_ambang, "reranker": RERANKER,
    }
    if "asal" in d and (d["asal"] == "awam").any():
        ringkas["per_asal"] = {}
        for nama in ["pasal", "awam"]:
            sub = jwb[jwb["asal"] == nama]
            ringkas["per_asal"][nama] = {"n": len(sub), "Hit@1": round(sub["hit1"].mean(), 3), "Hit@3": round(sub["hit3"].mean(), 3),
                                         "akurasi_sitasi": round(sub["sitasi_benar"].mean(), 3),
                                         "akurasi_sitasi_dengan_pasal_kembar": round(sub["sitasi_benar_kembar"].mean(), 3),
                                         "fallback_keliru": round(sub["fallback"].mean(), 3)}
        sub = jwb[jwb["asal"] == "awam"]
        ringkas["per_asal"]["awam"]["fakta_muncul_di_top3"] = round(float(sub["fakta_top3"].astype(float).mean()), 3)
    out = ROOT / "reports"
    tag = TAG + (f"_{gen.nama.split('/')[-1]}" if gen else "")
    d.to_csv(out / f"pipeline_{SET}_{MODE}{tag}_detail.csv", index=False)
    (out / f"pipeline_{SET}_{MODE}{tag}.json").write_text(json.dumps(ringkas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(ringkas, indent=2, ensure_ascii=False))
    gagal = jwb[~jwb["sitasi_benar"]][["id", "pertanyaan", "fallback", "keyakinan", "sumber_teratas"]]
    if len(gagal):
        print("\nPertanyaan yang gagal disitasi dengan benar:")
        print(gagal.to_string(index=False))


if __name__ == "__main__":
    main()
