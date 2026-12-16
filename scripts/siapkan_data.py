#!/usr/bin/env python3
"""Unduh dataset sumber dari Mendeley Data dan bangun chunk.

    python scripts/siapkan_data.py

Dataset: "Indonesian legislation as data: 90,588 norm units extracted from 378 official
regulatory PDFs (1945-2024) with resolvable provenance records".
Penulis: Muhammad Juan Al Qausar, Harjanto Prabowo, Yulyani Arifin, Sani Isa (Binus University).
DOI 10.17632/8wpjvhh7g2.1, lisensi CC BY 4.0 (wajib mencantumkan kredit penulis).
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
URL = "https://data.mendeley.com/public-api/zip/8wpjvhh7g2/download/1"


def main():
    tujuan = ROOT / "data_raw"
    if any(tujuan.glob("Indonesian legislation*/units.csv")):
        print("data mentah sudah ada:", tujuan)
    else:
        print("mengunduh dataset (sekitar 7 MB) ...")
        # Mendeley menolak (403) identitas bawaan Python. Cukup memperkenalkan diri dengan nama proyek.
        req = urllib.request.Request(URL, headers={"User-Agent": "legal-rag-student-project/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(tujuan)
    from src.chunking import bangun_chunk
    out = ROOT / "data" / "processed" / "chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = bangun_chunk()
    df.to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"{len(df)} chunk ditulis ke {out}")


if __name__ == "__main__":
    main()
