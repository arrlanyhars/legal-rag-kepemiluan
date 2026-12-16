#!/usr/bin/env python3
"""Tambah peraturan baru dari berkas teks, tanpa membangun ulang data utama.

    python scripts/tambah_peraturan.py peraturan.txt --jenis "Peraturan KPU" --nomor 3 --tahun 2026 --tentang "Kampanye pemilihan umum"
    python scripts/tambah_peraturan.py --daftar
    python scripts/tambah_peraturan.py --hapus "Peraturan KPU Nomor 3 Tahun 2026"

Berkas harus teks biasa dengan baris "BAB ..." dan "Pasal N" sendiri. PDF yang teksnya bisa
disalin bisa diubah dulu dengan `pdftotext -layout berkas.pdf`. PDF hasil pindaian belum bisa.
Hasilnya disimpan di data/tambahan/. Setelah itu aplikasi perlu dinyalakan ulang.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

from src.chunking import chunk_dari_unit, rapikan
from src.retrieval import PROC, TAMBAHAN

PASAL = re.compile(r"^Pasal\s+\d+[A-Z]?$")
BAB = re.compile(r"^BAB\s+[IVXLC]+[A-Z]?\b")
AWAL_BUTIR = re.compile(r"^(\(\d+\)|\d+\.|[a-z]\.)\s")
PENUTUP = re.compile(r"^(Ditetapkan di|Disahkan di|Diundangkan di)\b")


def teks_ke_unit(teks: str, dokumen: str) -> pd.DataFrame:
    """Ubah teks peraturan jadi tabel unit seperti units.csv di dataset. Bagian sebelum Pasal pertama dilewati."""
    unit, bab, ayat, sambung = [], None, None, False

    def tambah(tipe, isi, hal, baris):
        unit.append({"document_name": dokumen, "page_number": hal, "line_start": baris, "line_end": baris, "unit_id": len(unit) + 1,
                     "unit_type": tipe, "text_normalized": isi, "bab_marker": bab, "ayat_marker": ayat})

    for hal, halaman in enumerate(teks.split("\f"), start=1):       # \f = ganti halaman dari pdftotext
        for no, baris in enumerate(halaman.split("\n"), start=1):
            s = re.sub(r"\s+", " ", baris).strip()
            if not s:
                sambung = False
                continue
            if PENUTUP.match(s) and unit:
                return pd.DataFrame(unit)
            if BAB.match(s):
                bab, ayat, sambung = s, None, False
                tambah("heading_bab", s, hal, no)
            elif PASAL.match(s):
                ayat, sambung = None, False
                tambah("heading_pasal", s, hal, no)
            elif any(u["unit_type"] == "heading_pasal" for u in unit):
                m = re.match(r"^\((\d+)\)", s)
                if m:
                    ayat = m.group(1)
                if sambung and not AWAL_BUTIR.match(s) and unit[-1]["unit_type"] == "body":
                    unit[-1]["text_normalized"] += " " + s
                    unit[-1]["line_end"] = no
                else:
                    tambah("body", s, hal, no)
                sambung = True
            elif unit and unit[-1]["unit_type"] == "heading_bab":
                tambah("body", s, hal, no)                          # judul BAB ada di baris bawahnya
    return pd.DataFrame(unit)


def buat_chunk(teks: str, jenis: str, nomor: int, tahun: int, tentang: str) -> pd.DataFrame:
    judul = f"{jenis} Nomor {nomor} Tahun {tahun} tentang {rapikan(tentang)}"
    dokumen = "TAMBAHAN_" + re.sub(r"\W+", "_", f"{jenis} {nomor} {tahun}")
    u = teks_ke_unit(teks, dokumen)
    if u.empty or not (u["unit_type"] == "heading_pasal").any():
        raise ValueError('tidak ada baris "Pasal N" yang terbaca di berkas')
    u["indobert_token_count"] = (u["text_normalized"].str.split().str.len() * 1.33).round().clip(lower=1).astype(int)
    return chunk_dari_unit(u, {dokumen: {"jenis": jenis, "judul": judul}})


def _baca() -> pd.DataFrame:
    p = TAMBAHAN / "chunks.jsonl"
    return pd.read_json(p, lines=True) if p.exists() and p.stat().st_size else pd.DataFrame()


def _simpan(df: pd.DataFrame):
    TAMBAHAN.mkdir(parents=True, exist_ok=True)
    for f in TAMBAHAN.glob("emb_*.npy"):      # vektor tambahan dihitung ulang, jumlahnya sedikit
        f.unlink()
    (TAMBAHAN / "chunks.jsonl").write_text(df.to_json(orient="records", lines=True, force_ascii=False) if len(df) else "", encoding="utf-8")


def _sudah_ada(awalan: str) -> str | None:
    """Judul peraturan yang sama (jenis, nomor, tahun) di data utama atau tambahan."""
    utama = pd.read_json(PROC / "chunks.jsonl", lines=True)
    semua = pd.concat([utama, _baca()], ignore_index=True)
    cocok = semua["judul"].drop_duplicates()
    cocok = cocok[cocok.str.lower().str.match(re.escape(awalan.lower()) + r"(\s|$)")]
    return cocok.iloc[0] if len(cocok) else None


def main():
    a = argparse.ArgumentParser(description="Tambah atau hapus peraturan di data/tambahan/")
    a.add_argument("berkas", nargs="?")
    a.add_argument("--jenis")
    a.add_argument("--nomor", type=int)
    a.add_argument("--tahun", type=int)
    a.add_argument("--tentang")
    a.add_argument("--paksa", action="store_true", help="tambahkan walau nomor dan tahunnya sudah ada")
    a.add_argument("--daftar", action="store_true")
    a.add_argument("--hapus", metavar="AWAL_JUDUL")
    o = a.parse_args()

    ada = _baca()
    if o.daftar:
        for j, n in (ada.groupby("judul").size().items() if len(ada) else []):
            print(f"{n:5d} chunk  {j}")
        print("total tambahan:", len(ada))
        return
    if o.hapus:
        if not len(ada):
            sys.exit("belum ada peraturan tambahan")
        buang = ada["judul"].str.lower().str.match(re.escape(o.hapus.lower()) + r"(\s|$)")
        _simpan(ada[~buang])
        print(f"{int(buang.sum())} chunk dihapus. Nyalakan ulang aplikasinya.")
        return
    if not all([o.berkas, o.jenis, o.nomor, o.tahun, o.tentang]):
        a.error("perlu berkas, --jenis, --nomor, --tahun, dan --tentang")

    lama = _sudah_ada(f"{o.jenis} Nomor {o.nomor} Tahun {o.tahun}")
    if lama and not o.paksa:
        sys.exit(f"sudah ada: {lama}\npakai --paksa kalau tetap mau ditambahkan")
    baru = buat_chunk(Path(o.berkas).read_text(encoding="utf-8"), o.jenis, o.nomor, o.tahun, o.tentang)
    _simpan(pd.concat([ada, baru], ignore_index=True))
    print(f"{len(baru)} chunk ditambahkan ({int(baru['layak_indeks'].sum())} diindeks, {baru['pasal'].nunique()} Pasal).")
    print("Nyalakan ulang aplikasinya. Embedding untuk tambahan dihitung saat aplikasi start.")


if __name__ == "__main__":
    main()
