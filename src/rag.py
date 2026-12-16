"""Alur RAG: pertanyaan -> retrieval -> rerank -> jawaban bersitasi atau fallback.

Dua cara menyusun jawaban:
  ekstraktif : mengutip Pasal teratas apa adanya, lengkap dengan sumbernya.
               Tidak bisa mengarang, jadi ini jalur yang selalu tersedia.
  llm        : model bahasa meringkas Pasal teratas. Lebih enak dibaca tapi
               bisa salah, jadi nomor Pasal dan angkanya dicek dulu.

Fallback: kalau skor keyakinan di bawah ambang, sistem menolak menjawab.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import pandas as pd
from typing import Optional

from src.chunking import judul_pendek
from src.tag import tag_domain


# Kosakata sehari-hari yang berbeda dari istilah di peraturan. Perluasan ditambahkan di belakang
# pertanyaan (kata aslinya tetap ada), jadi pertanyaan yang sudah memakai istilah resmi tidak berubah.
ISTILAH = {
    "pencoblosan": "pemungutan suara", "mencoblos": "memberikan suara", "nyoblos": "memberikan suara",
    "coblos": "memberikan suara", "pilpres": "pemilihan umum presiden dan wakil presiden",
    "pileg": "pemilihan umum anggota dewan perwakilan rakyat", "pilkada": "pemilihan kepala daerah",
    "dpt": "daftar pemilih tetap", "dps": "daftar pemilih sementara", "golput": "tidak menggunakan hak pilih",
    "suara sah": "surat suara sah", "bilik suara": "bilik pemungutan suara",
}


def perluas_istilah(q: str) -> str:
    """Tambahkan istilah resmi untuk kata sehari-hari. Hanya mencocokkan kata utuh."""
    tambahan = [resmi for kata, resmi in ISTILAH.items() if re.search(rf"\b{re.escape(kata)}\b", q, re.I)
                and resmi.lower() not in q.lower()]
    return q if not tambahan else f"{q} ({'; '.join(tambahan)})"


def _bersih(x):
    """NaN pandas (kolom kosong) tidak bisa diserialisasi ke JSON; ganti jadi None."""
    return None if x is None or (not isinstance(x, str) and pd.isna(x)) else x


def rentang_baris(c) -> str:
    """'3-20', atau '22 sampai halaman 20 baris 13' kalau Pasalnya menyambung ke halaman berikut."""
    awal, akhir = int(c["baris_awal"]), int(c["baris_akhir"])
    hal_akhir = c.get("halaman_akhir")
    if _bersih(hal_akhir) is not None and int(hal_akhir) > int(c["halaman_awal"]):
        return f"{awal} sampai halaman {int(hal_akhir)} baris {akhir}"
    return f"{awal}-{akhir}"


def tahun_dari_judul(judul: str) -> Optional[int]:
    """Tahun peraturan dari judul ('... Nomor 23 Tahun 2003 tentang ...'), atau None."""
    m = re.search(r"Tahun (\d{4})", judul or "")
    return int(m.group(1)) if m else None

TEKS_FALLBACK = ("Maaf, saya tidak menemukan ketentuan yang relevan untuk pertanyaan itu di kumpulan "
                 "peraturan kepemiluan yang saya miliki. Coba tulis ulang dengan istilah yang lebih spesifik.")
DISCLAIMER = "Ini alat bantu pencarian peraturan, bukan nasihat hukum."


@dataclass
class Konfigurasi:
    dense_model: str = "intfloat/multilingual-e5-base"
    reranker: Optional[str] = None           # None = tanpa rerank
    gunakan_bm25: bool = False               # False = dense saja (final, terbaik di set dev); True = hybrid dengan BM25 (RRF)
    n_kandidat: int = 30
    top_k: int = 3
    ambang: float = 0.0                      # skor keyakinan minimum; di bawahnya = fallback
    sumber_skor: str = "rerank"              # "rerank" atau "dense"
    maks_karakter: int = 700


@dataclass
class Hasil:
    jawaban: str
    fallback: bool
    keyakinan: float
    sumber: list = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)
    ditolak_llm: str = ""                    # alasan jawaban LLM dibuang (kosong = tidak dibuang)
    mode: str = "ekstraktif"                 # cara jawaban yang ditampilkan disusun


class RAG:
    def __init__(self, retriever, konfigurasi: Konfigurasi | None = None, generator=None):
        self.r = retriever
        self.cfg = konfigurasi or Konfigurasi()
        self.generator = generator

    # retrieval
    def cari(self, q: str):
        """Kembalikan (daftar (indeks, skor) terurut, skor keyakinan, waktu)."""
        c, waktu = self.cfg, {}
        t0 = time.perf_counter()
        dense = self.r.cari_dense(q, c.dense_model, c.n_kandidat)
        skor_dense = {i: s for i, s in dense}
        if c.gunakan_bm25:
            kandidat = self.r.rrf([[i for i, _ in dense], [i for i, _ in self.r.cari_bm25(q, c.n_kandidat)]])[:c.n_kandidat]
        else:
            kandidat = [i for i, _ in dense]
        waktu["retrieval"] = (time.perf_counter() - t0) * 1000
        if c.reranker:
            t1 = time.perf_counter()
            urut = self.r.rerank(q, kandidat, c.reranker)
            waktu["rerank"] = (time.perf_counter() - t1) * 1000
        else:
            urut = [(i, skor_dense.get(i, 0.0)) for i in kandidat]
        keyakinan = urut[0][1] if c.sumber_skor == "rerank" and c.reranker else skor_dense.get(urut[0][0], 0.0)
        return urut, float(keyakinan), waktu

    # jawaban
    def _sumber(self, urut):
        out = []
        for i, s in urut[: self.cfg.top_k]:
            c = self.r.chunks.iloc[i]
            out.append({"chunk_id": c["chunk_id"], "judul": c["judul"], "pasal": _bersih(c["pasal"]), "bab": _bersih(c["bab"]),
                        "tahun": tahun_dari_judul(c["judul"]), "tag": tag_domain(c["judul"]), "halaman": int(c["halaman_awal"]), "baris": rentang_baris(c),
                        "skor": round(float(s), 4), "teks": c["teks"], "dokumen": c["dokumen"]})
        return out

    @staticmethod
    def _potong(teks: str, maks: int) -> str:
        if len(teks) <= maks:
            return teks
        pot = teks[:maks].rsplit(" ", 1)[0]
        return pot + " ..."

    @staticmethod
    def _peringatan_lebih_baru(sumber, sebutan: str) -> str:
        """Peringatan kalau sumber teratas lebih lama dari sumber lain; kosong kalau tidak perlu."""
        tahun_utama = sumber[0].get("tahun")
        lebih_baru = sorted({x["tahun"] for x in sumber[1:] if x.get("tahun") and tahun_utama and x["tahun"] > tahun_utama})
        if not lebih_baru:
            return ""
        return (f"\n\nPerhatian: {sebutan} terbit tahun {tahun_utama}, sedangkan sumber lain ada yang lebih baru "
                f"(tahun {', '.join(map(str, lebih_baru))}). Aturan lama bisa sudah diubah atau dicabut, jadi periksa juga ketentuan yang lebih baru.")

    def _jawab_ekstraktif(self, sumber):
        s = sumber[0]
        pasal, isi = s["pasal"], s["teks"]                  # sebagian dokumen tidak punya nomor Pasal
        awal = f"Menurut {judul_pendek(s['judul'], 110)}" + (f", {pasal}:" if pasal else ":")
        if pasal:
            isi = re.sub(r"^" + re.escape(str(pasal)) + r"\.?\s*", "", isi)
        lain = [f"{x['pasal']} ({judul_pendek(x['judul'], 60)})" if x["pasal"] else judul_pendek(x["judul"], 60) for x in sumber[1:]]
        teks = f"{awal} {self._potong(isi, self.cfg.maks_karakter)}" + self._peringatan_lebih_baru(sumber, "peraturan di atas")
        if lain:
            teks += "\n\nKetentuan terkait: " + "; ".join(lain) + "."
        return teks

    def jawab(self, q: str, mode: str = "ekstraktif") -> Hasil:
        t_awal = time.perf_counter()
        if not q or not q.strip():
            return Hasil(TEKS_FALLBACK, True, 0.0)
        urut, keyakinan, waktu = self.cari(perluas_istilah(q.strip()))
        sumber = self._sumber(urut)
        if keyakinan < self.cfg.ambang:
            waktu["total"] = (time.perf_counter() - t_awal) * 1000
            return Hasil(TEKS_FALLBACK, True, keyakinan, sumber, waktu)
        if mode == "llm" and self.generator is not None:
            from src.generator import periksa
            t1 = time.perf_counter()
            try:
                teks = self.generator.jawab(q, sumber)
                valid, alasan = periksa(teks, sumber)
            except Exception as e:           # kuota habis, jaringan putus, dsb: tetap jawab dengan kutipan
                kode = getattr(getattr(e, "response", None), "status_code", None)
                teks, valid, alasan = "", False, f"galat LLM: {type(e).__name__}" + (f" {kode}" if kode else "")
            waktu["generasi"] = (time.perf_counter() - t1) * 1000
            if valid and "tidak ditemukan" in teks.lower():
                # retrieval cukup yakin (di atas ambang) tetapi model menyerah: percaya retrieval, bukan model kecil
                valid, alasan = False, "model menyatakan tidak ditemukan padahal retrieval yakin"
            if not valid:                       # jangan tampilkan jawaban yang tidak lolos pemeriksaan
                waktu["total"] = (time.perf_counter() - t_awal) * 1000
                return Hasil(self._jawab_ekstraktif(sumber), False, keyakinan, sumber, waktu, ditolak_llm=alasan)
            teks += self._peringatan_lebih_baru(sumber, "sumber teratas")   # ditambahkan sistem, bukan oleh model
            dipakai = "llm"
        else:
            teks, dipakai = self._jawab_ekstraktif(sumber), "ekstraktif"
        waktu["total"] = (time.perf_counter() - t_awal) * 1000
        return Hasil(teks, False, keyakinan, sumber, waktu, mode=dipakai)
