"""Pengambilan sampel Pasal untuk set evaluasi.

Dua sampel yang saling lepas (tidak ada Pasal yang sama):
  dev  : dipakai untuk menyetel sistem
  uji  : ditulis pertanyaannya oleh anggota kelompok, TIDAK dipakai menyetel

Syarat Pasal yang boleh dipilih: Pasal utuh (bukan lanjutan), layak diindeks,
panjang sedang, bukan perubahan peraturan, bukan Pasal definisi, penutup, atau
'mulai berlaku'. Penyebaran antar-dokumen dijaga supaya tidak didominasi satu
peraturan, dan jenis peraturan selain PKPU dan Perbawaslu dijamin terwakili.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SEED = 2026
TOLAK = re.compile(r"berbunyi sebagai berikut|diubah|disisipkan|ditambahkan|dihapus|dicabut|"
                   r"mulai berlaku|diundangkan|yang dimaksud dengan|cukup jelas|"
                   r"penjelasan|lampiran|tabel|sebagaimana tercantum", re.I)
MIN_TOKEN, MAX_TOKEN = 35, 200
KUOTA_MIN = {"Undang-Undang": 10, "Peraturan Pemerintah": 8, "Peraturan Presiden": 8,
             "Peraturan Menteri": 4, "Peraturan Mahkamah Agung": 3, "Perppu": 3}


def kandidat(chunks: pd.DataFrame) -> pd.DataFrame:
    """Pasal yang layak dijadikan bahan pertanyaan."""
    c = chunks[(chunks["layak_indeks"]) & (chunks["jenis_chunk"] == "pasal")].copy()
    c = c[c["n_token"].between(MIN_TOKEN, MAX_TOKEN)]
    c = c[c.apply(lambda r: bool(r["pasal"]) and r["teks"].startswith(str(r["pasal"])), axis=1)]  # Pasal utuh
    c = c[~c["teks"].str.contains(TOLAK)]
    c = c[~c["pasal"].fillna("").str.fullmatch(r"Pasal 1\.?", case=False)]
    c = c[c["teks"].str.split().str.len() >= 18]
    c = c.drop_duplicates("teks")
    return c


def ambil(c: pd.DataFrame, n: int, maks_per_dokumen: int, rng, sudah: set[str]) -> pd.DataFrame:
    """Sampel n Pasal: kuota minimum jenis langka dulu, sisanya acak, maks per dokumen."""
    c = c[~c["chunk_id"].isin(sudah)].sample(frac=1.0, random_state=int(rng.integers(1e9)))
    terpilih, per_dok = [], {}

    def coba(baris):
        if per_dok.get(baris["dokumen"], 0) >= maks_per_dokumen:
            return False
        terpilih.append(baris)
        per_dok[baris["dokumen"]] = per_dok.get(baris["dokumen"], 0) + 1
        return True

    for jenis, kuota in KUOTA_MIN.items():
        k = int(round(kuota * n / 60))
        got = 0
        for _, b in c[c["jenis"] == jenis].iterrows():
            if got >= k or len(terpilih) >= n:
                break
            if coba(b):
                got += 1
    sisa = {b["chunk_id"] for b in terpilih}
    for _, b in c.iterrows():
        if len(terpilih) >= n:
            break
        if b["chunk_id"] not in sisa and coba(b):
            sisa.add(b["chunk_id"])
    return pd.DataFrame(terpilih).reset_index(drop=True)


def sampel_dev_dan_uji(chunks: pd.DataFrame, n_dev: int = 60, n_uji: int = 100):
    c = kandidat(chunks)
    rng = np.random.default_rng(SEED)
    dev = ambil(c, n_dev, 2, rng, set())
    uji = ambil(c, n_uji, 3, rng, set(dev["chunk_id"]))
    assert not set(dev["chunk_id"]) & set(uji["chunk_id"])
    return dev, uji


if __name__ == "__main__":
    ch = pd.read_json("data/processed/chunks.jsonl", lines=True)
    dev, uji = sampel_dev_dan_uji(ch)
    print("kandidat:", len(kandidat(ch)))
    print("dev", len(dev), dev["jenis"].value_counts().to_dict())
    print("uji", len(uji), uji["jenis"].value_counts().to_dict())
    dev.to_json("data/processed/sampel_dev.jsonl", orient="records", lines=True, force_ascii=False)
    uji.to_json("data/processed/sampel_uji.jsonl", orient="records", lines=True, force_ascii=False)


# Pasal kembar
def kunci_kembar(teks: str) -> str:
    """Kunci untuk mendeteksi Pasal yang isinya sama persis kecuali angka (nomor Pasal, rujukan, tahun)."""
    t = re.sub(r"[^a-z ]+", " ", teks.lower())
    return re.sub(r"\s+", " ", t).strip()


def peta_kembar(chunks: pd.DataFrame, min_huruf: int = 100) -> dict[str, set[str]]:
    """chunk_id -> himpunan chunk_id yang isinya kembar (termasuk dirinya sendiri)."""
    grup: dict[str, list[str]] = {}
    for cid, teks in zip(chunks["chunk_id"], chunks["teks"]):
        k = kunci_kembar(teks)
        if len(k) >= min_huruf:
            grup.setdefault(k, []).append(cid)
    peta = {}
    for ids in grup.values():
        if len(ids) > 1:
            for i in ids:
                peta[i] = set(ids)
    return peta


def perluas_gold(gold_ids, peta: dict[str, set[str]]) -> set[str]:
    out = set(gold_ids)
    for g in gold_ids:
        out |= peta.get(g, set())
    return out
