"""Retrieval: BM25, dense (sentence-transformers), gabungan RRF, dan rerank cross-encoder.

Embedding disimpan di data/processed/ supaya tidak dihitung ulang.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.chunking import teks_untuk_indeks

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RRF_K = 60
STOP = set("""yang dan di ke dari untuk dalam dengan pada atau adalah sebagaimana dimaksud ayat huruf angka
itu ini oleh sebagai akan dapat harus wajib serta bagi tersebut yaitu antara dalam tanpa jika dalam hal
setiap para telah sudah tidak bukan pasal""".split())

# prefiks wajib untuk keluarga e5: tanpa itu kualitas turun
PREFIKS = {"intfloat/multilingual-e5-base": ("query: ", "passage: "),
           "intfloat/multilingual-e5-small": ("query: ", "passage: "),
           "intfloat/multilingual-e5-large": ("query: ", "passage: ")}


def tokenisasi(teks: str) -> list[str]:
    return [t for t in re.findall(r"\w+", teks.lower()) if t not in STOP]


def muat_chunk() -> pd.DataFrame:
    df = pd.read_json(PROC / "chunks.jsonl", lines=True)
    return df[df["layak_indeks"]].reset_index(drop=True)


def _slug(nama: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", nama.lower()).strip("_")


class Retriever:
    def __init__(self, chunks: pd.DataFrame | None = None):
        self.chunks = chunks if chunks is not None else muat_chunk()
        self.ids = self.chunks["chunk_id"].tolist()
        self.teks_indeks = [teks_untuk_indeks(r) for r in self.chunks.to_dict("records")]
        self._bm25 = None
        self._dense: dict[str, tuple] = {}
        self._rerank: dict[str, object] = {}

    # BM25
    def bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi([tokenisasi(t) for t in self.teks_indeks])
        return self._bm25

    def cari_bm25(self, q: str, k: int = 100) -> list[tuple[int, float]]:
        s = self.bm25().get_scores(tokenisasi(q))
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx]

    # dense
    def _muat_dense(self, nama: str):
        if nama in self._dense:
            return self._dense[nama]
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(nama)
        model.max_seq_length = min(getattr(model, "max_seq_length", 512) or 512, 512)
        berkas = PROC / f"emb_{_slug(nama)}.npy"
        awalan_q, awalan_p = PREFIKS.get(nama, ("", ""))
        if berkas.exists() and len(np.load(berkas, mmap_mode="r")) == len(self.ids):
            vek = np.load(berkas)
        else:
            t0 = time.time()
            # urutkan menurut panjang supaya padding minimal, lalu kembalikan urutan asli
            urut = np.argsort([len(t) for t in self.teks_indeks])
            teks = [awalan_p + self.teks_indeks[i] for i in urut]
            e = model.encode(teks, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            vek = np.zeros_like(e)
            vek[urut] = e
            np.save(berkas, vek.astype(np.float32))
            print(f"  embedding {nama}: {time.time() - t0:.0f} detik")
        self._dense[nama] = (model, vek, awalan_q)
        return self._dense[nama]

    def cari_dense(self, q: str, nama: str, k: int = 100) -> list[tuple[int, float]]:
        model, vek, awalan_q = self._muat_dense(nama)
        qv = model.encode([awalan_q + q], normalize_embeddings=True)[0]
        s = vek @ qv
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx]

    # gabungan dan rerank
    @staticmethod
    def rrf(daftar: list[list[int]], k: int = RRF_K) -> list[int]:
        skor: dict[int, float] = {}
        pertama: dict[int, int] = {}
        for d in daftar:
            for rank, i in enumerate(d, start=1):
                skor[i] = skor.get(i, 0.0) + 1.0 / (k + rank)
                pertama.setdefault(i, len(pertama))
        return sorted(skor, key=lambda i: (-skor[i], pertama[i]))

    def cari_hybrid(self, q: str, nama: str, k: int = 100) -> list[int]:
        return self.rrf([[i for i, _ in self.cari_dense(q, nama, k)], [i for i, _ in self.cari_bm25(q, k)]])[:k]

    def rerank(self, q: str, kandidat: list[int], nama: str) -> list[tuple[int, float]]:
        if nama not in self._rerank:
            from sentence_transformers import CrossEncoder
            self._rerank[nama] = CrossEncoder(nama, max_length=512)
        ce = self._rerank[nama]
        skor = ce.predict([(q, self.teks_indeks[i]) for i in kandidat], batch_size=16, show_progress_bar=False)
        urut = np.argsort(-np.asarray(skor), kind="stable")
        return [(kandidat[int(j)], float(skor[j])) for j in urut]
