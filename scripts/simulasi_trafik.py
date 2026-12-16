#!/usr/bin/env python3
"""Simulasi trafik dua minggu ke API yang sedang berjalan, untuk memperlihatkan pemantauan.

    uvicorn src.api:app --port 8011      # terminal lain
    python scripts/simulasi_trafik.py http://localhost:8011

Minggu 1: pertanyaan normal (dari set dev, sebagian diulang) dan beberapa di luar topik.
Minggu 2: pertanyaan bergeser ke hal yang tidak ada di data (pilkada, dana kampanye daring,
sengketa hasil di MK, dll.) dan banyak di luar topik. Fallback rate seharusnya naik dan memicu alarm.
Ini SIMULASI, bukan trafik pengguna sungguhan. Log asli dikosongkan sesudahnya.
"""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
import pandas as pd

from scripts.laporan_monitoring import baca, ringkas

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8011"
LOG = ROOT / "logs" / "permintaan.jsonl"

BERGESER = [
    "Bagaimana aturan kampanye di media sosial dan platform digital?", "Berapa batas dana kampanye perseorangan?",
    "Bagaimana cara mengajukan sengketa hasil pemilu ke Mahkamah Konstitusi?", "Apa sanksi politik uang saat kampanye?",
    "Kapan jadwal pemilihan kepala daerah serentak?", "Bagaimana aturan debat calon presiden?",
    "Apa syarat usia minimal calon presiden?", "Bagaimana aturan penggunaan e-voting?", "Siapa yang boleh menjadi saksi di TPS?",
    "Berapa ambang batas parlemen?", "Bagaimana cara melaporkan hoaks pemilu?", "Apa aturan pemilu untuk penyandang disabilitas?",
    "Bagaimana cara membuat KTP baru?", "Berapa harga tiket pesawat ke Medan?", "Apa itu inflasi?",
    "Bagaimana cara mendaftar BPJS?", "Siapa presiden pertama Indonesia?", "Apa resep rendang?",
    "Bagaimana cara menghitung pajak kendaraan?", "Apa saja rukun Islam?",
]


def kirim(klien, daftar):
    for q in daftar:
        r = klien.post(f"{URL}/tanya", json={"pertanyaan": q}, timeout=60)
        r.raise_for_status()
        time.sleep(0.02)


def main():
    dev = pd.read_json(ROOT / "data" / "eval" / "dev_set.jsonl", lines=True)
    jawab = dev[dev["dapat_dijawab"]]["pertanyaan"].tolist()
    luar = dev[~dev["dapat_dijawab"]]["pertanyaan"].tolist()
    minggu1 = jawab + jawab[:20] + luar[:4]
    minggu2 = BERGESER * 2 + jawab[:12] + luar
    base = None
    det = ROOT / "reports" / "pipeline_dev_ekstraktif_detail.csv"
    if det.exists():
        d = pd.read_csv(det)
        base = round(float(d.loc[d["dapat_dijawab"] & ~d["fallback"], "keyakinan"].median()), 3)
    hasil = {}
    with httpx.Client() as klien:
        for nama, daftar in [("minggu_1", minggu1), ("minggu_2", minggu2)]:
            LOG.write_text("", encoding="utf-8")
            kirim(klien, daftar)
            salin = ROOT / "logs" / f"simulasi_{nama}.jsonl"
            shutil.copy(LOG, salin)
            hasil[nama] = ringkas(baca(salin), base)
            print(f"\n=== {nama}: {hasil[nama]['permintaan']} permintaan ===")
            print(json.dumps(hasil[nama], indent=2, ensure_ascii=False))
    LOG.write_text("", encoding="utf-8")
    (ROOT / "reports" / "monitoring_simulasi.json").write_text(json.dumps(hasil, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
