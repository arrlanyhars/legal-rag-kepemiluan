"""Test pemuat set uji dengan lembar kerja sintetis yang diisi lewat kode."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from src.sampling import kunci_kembar, peta_kembar, perluas_gold

spec = importlib.util.spec_from_file_location("muat_set_uji", Path(__file__).resolve().parents[1] / "scripts" / "muat_set_uji.py")
muat_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(muat_mod)

CHUNKS = pd.DataFrame([
    {"chunk_id": "a#1", "teks": "Pasal 5 Anggota panitia yang berhalangan tetap diganti paling lambat 7 hari sejak dinyatakan berhalangan tetap oleh ketua."},
    {"chunk_id": "b#1", "teks": "Pasal 9 Sekretariat berada di bawah dan bertanggung jawab kepada pimpinan lembaga serta dipimpin seorang kepala sekretariat."},
])


def buat_xlsx(path, baris, luar=()):
    wb = Workbook()
    ws = wb.active
    ws.title = "Petunjuk"
    a = wb.create_sheet("Anggota 1")
    a.append(["No", "ID", "Peraturan", "Pasal", "Isi", "Pertanyaan", "Jenis", "Jawaban", "Catatan"])
    for i, b in enumerate(baris, start=1):
        a.append([i, b[0], "x", "Pasal", "isi", b[1], b[2], b[3], None])
    lt = wb.create_sheet("Di luar topik")
    lt.append(["petunjuk"]); lt.append([]); lt.append(["Nama", "Jenis", "Pertanyaan"])
    lt.append(["(contoh)", "x", "Contoh jangan dihitung?"])
    for q in luar:
        lt.append(["Anggota 1", "Tidak nyambung sama sekali", q])
    wb.save(path)


def test_pertanyaan_valid_dimuat_dengan_gold_dan_skip_diabaikan(tmp_path):
    p = tmp_path / "l.xlsx"
    buat_xlsx(p, [("a#1", "Berapa lama pengganti panitia yang berhenti harus ditetapkan?", "angka atau syarat", "7 hari"),
                  ("b#1", "SKIP", None, None), ("b#1", None, None, None)])
    df, lap = muat_mod.muat(p, CHUNKS)
    assert len(df) == 1 and df.loc[0, "gold_ids"] == ["a#1"]
    assert lap["per_sheet"]["Anggota 1"] == {"terisi": 1, "skip": 1, "kosong": 1}


def test_pertanyaan_yang_menyebut_nomor_pasal_diberi_peringatan(tmp_path):
    p = tmp_path / "l.xlsx"
    buat_xlsx(p, [("a#1", "Apa bunyi Pasal 5?", "angka atau syarat", "x")])
    _, lap = muat_mod.muat(p, CHUNKS)
    assert any("nomor Pasal" in x for x in lap["peringatan"])


def test_pertanyaan_yang_disalin_dari_pasal_diberi_peringatan(tmp_path):
    p = tmp_path / "l.xlsx"
    salin = "Anggota panitia yang berhalangan tetap diganti paling lambat 7 hari sejak dinyatakan berhalangan tetap oleh ketua"
    buat_xlsx(p, [("a#1", salin, "angka atau syarat", "x")])
    _, lap = muat_mod.muat(p, CHUNKS)
    assert any("terlalu mirip" in x for x in lap["peringatan"])


def test_pertanyaan_ganda_dan_jenis_kosong_diberi_peringatan(tmp_path):
    p = tmp_path / "l.xlsx"
    buat_xlsx(p, [("a#1", "Berapa lama pengganti harus ditetapkan?", None, "x"), ("b#1", "berapa lama pengganti harus ditetapkan?", "x", "x")])
    _, lap = muat_mod.muat(p, CHUNKS)
    teks = " ".join(lap["peringatan"])
    assert "ganda" in teks and "jenis kosong" in teks


def test_pertanyaan_di_luar_topik_dimuat_dan_contoh_diabaikan(tmp_path):
    p = tmp_path / "l.xlsx"
    buat_xlsx(p, [], luar=["Bagaimana membuat nasi goreng?", "Siapa juara piala dunia?"])
    df, lap = muat_mod.muat(p, CHUNKS)
    assert len(df) == 2 and not df["dapat_dijawab"].any()


def test_pasal_kembar_dikenali_walau_nomor_rujukannya_beda():
    a = "Pasal 129 (1) Tim seleksi sebagaimana dimaksud dalam Pasal 128 melaksanakan tugasnya secara terbuka dengan melibatkan partisipasi masyarakat dan lembaga."
    b = "Pasal 32 (1) Tim seleksi sebagaimana dimaksud dalam Pasal 31 melaksanakan tugasnya secara terbuka dengan melibatkan partisipasi masyarakat dan lembaga."
    c = "Pasal 7 Isi yang sama sekali berbeda tentang penghitungan suara di tempat pemungutan suara pada hari pemilihan umum berlangsung."
    ch = pd.DataFrame({"chunk_id": ["a", "b", "c"], "teks": [a, b, c]})
    peta = peta_kembar(ch)
    assert perluas_gold(["a"], peta) == {"a", "b"} and perluas_gold(["c"], peta) == {"c"}
    assert kunci_kembar("Pasal 12, ayat (3)!") == "pasal ayat"
