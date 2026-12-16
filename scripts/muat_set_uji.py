#!/usr/bin/env python3
"""Baca lembar kerja yang sudah diisi anggota kelompok dan buat set uji.

    python scripts/muat_set_uji.py lembar_kerja/Lembar_Kerja_Evaluasi_Legal_RAG.xlsx

Hasil: data/eval/uji_set.jsonl dan reports/validasi_set_uji.json (peringatan kualitas).
Peringatan yang dicek: pertanyaan kosong, SKIP, menyebut nomor Pasal, terlalu mirip
dengan teks Pasal (disalin), pertanyaan ganda, dan jenis yang kosong.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from openpyxl import load_workbook

from src.retrieval import tokenisasi

MIRIP_MAKS = 0.6


def jaccard(a: str, b: str) -> float:
    x, y = set(tokenisasi(a)), set(tokenisasi(b))
    return len(x & y) / len(x | y) if x | y else 0.0


def muat(path: Path, chunks: pd.DataFrame):
    teks_chunk = dict(zip(chunks["chunk_id"], chunks["teks"]))
    wb = load_workbook(path, data_only=True)
    baris, laporan = [], {"per_sheet": {}, "peringatan": []}
    sudah = set()
    for nama in wb.sheetnames:
        if not nama.startswith("Anggota"):
            continue
        ws = wb[nama]
        terisi = skip = kosong = 0
        for no, r in enumerate(ws.iter_rows(min_row=2, values_only=True), start=1):
            _, cid, _, pasal, isi, tanya, jenis, jawab, catatan = (list(r) + [None] * 9)[:9]
            if not cid:
                continue
            tanya = (tanya or "").strip()
            if not tanya:
                kosong += 1
                continue
            if tanya.upper().startswith("SKIP"):
                skip += 1
                continue
            idb = f"uji-{nama.split()[-1]}-{no:02d}"
            if re.search(r"\bpasal\s+\d+", tanya, re.I):
                laporan["peringatan"].append(f"{idb}: pertanyaan menyebut nomor Pasal")
            sim = jaccard(tanya, teks_chunk.get(cid, ""))
            if sim > MIRIP_MAKS:
                laporan["peringatan"].append(f"{idb}: terlalu mirip dengan teks Pasal (jaccard {sim:.2f})")
            if tanya.lower() in sudah:
                laporan["peringatan"].append(f"{idb}: pertanyaan ganda")
            sudah.add(tanya.lower())
            if not jenis:
                laporan["peringatan"].append(f"{idb}: jenis kosong")
            baris.append({"id": idb, "pertanyaan": tanya, "jawaban_acuan": (jawab or "").strip(), "gold_ids": [cid],
                          "jenis": jenis or "", "dapat_dijawab": True, "kemiripan_dengan_pasal": round(sim, 3)})
            terisi += 1
        laporan["per_sheet"][nama] = {"terisi": terisi, "skip": skip, "kosong": kosong}
    if "Di luar topik" in wb.sheetnames:
        n = 0
        for r in wb["Di luar topik"].iter_rows(min_row=4, values_only=True):
            nama, jenis, tanya = (list(r) + [None] * 3)[:3]
            if not tanya or str(nama).startswith("(contoh)"):
                continue
            n += 1
            baris.append({"id": f"uji-x{n:02d}", "pertanyaan": str(tanya).strip(), "jawaban_acuan": "", "gold_ids": [],
                          "jenis": jenis or "di luar topik", "dapat_dijawab": False, "kemiripan_dengan_pasal": None})
        laporan["per_sheet"]["Di luar topik"] = {"terisi": n}
    laporan["total"] = {"dapat_dijawab": sum(b["dapat_dijawab"] for b in baris),
                        "di_luar_topik": sum(not b["dapat_dijawab"] for b in baris)}
    return pd.DataFrame(baris), laporan


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "lembar_kerja" / "Lembar_Kerja_Evaluasi_Legal_RAG.xlsx"
    chunks = pd.read_json(ROOT / "data" / "processed" / "chunks.jsonl", lines=True)
    df, lap = muat(path, chunks)
    (ROOT / "data" / "eval").mkdir(parents=True, exist_ok=True)
    df.to_json(ROOT / "data" / "eval" / "uji_set.jsonl", orient="records", lines=True, force_ascii=False)
    (ROOT / "reports" / "validasi_set_uji.json").write_text(json.dumps(lap, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(lap["total"]), "peringatan:", len(lap["peringatan"]))
    for p in lap["peringatan"][:15]:
        print(" -", p)


if __name__ == "__main__":
    main()
