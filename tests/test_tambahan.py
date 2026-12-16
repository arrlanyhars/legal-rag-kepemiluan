"""Tes tag topik dan penambahan peraturan dari teks (tanpa model besar)."""
import pytest

from scripts.tambah_peraturan import buat_chunk
from src.rag import rentang_baris
from src.tag import tag_domain

TEKS = """PERATURAN CONTOH
Menimbang : bagian pembuka yang tidak ikut diambil.
BAB I
KETENTUAN KAMPANYE
Pasal 1
(1) Peserta pemilihan contoh wajib melaporkan jadwal kampanye paling lambat
3 (tiga) hari sebelum kegiatan dimulai kepada panitia setempat.
(2) Laporan sebagaimana dimaksud pada ayat (1) disampaikan secara tertulis kepada panitia.
Pasal 2
Panitia setempat mencatat setiap laporan kampanye dan menyimpannya selama satu tahun penuh.
Ditetapkan di Jakarta
tanda tangan yang tidak ikut diambil
"""


def test_tag_dari_judul():
    assert tag_domain("Peraturan KPU Nomor 15 Tahun 2023 tentang Kampanye pemilihan umum") == ["kampanye"]
    assert tag_domain("Peraturan Bawaslu Nomor 1 Tahun 2023 tentang Pengawasan kampanye") == ["kampanye", "pengawasan"]
    assert tag_domain("Peraturan KPU Nomor 34 Tahun 2018 tentang Dana kampanye") == ["dana kampanye"]
    assert tag_domain("UUD 1945 Tahun 1999") == ["dasar hukum"]
    assert tag_domain("Perppu Nomor 1 Tahun 2009") == ["umum"]


def test_teks_dipotong_per_pasal_dengan_judul_lengkap():
    df = buat_chunk(TEKS, "Peraturan KPU", 99, 2030, "Kampanye contoh")
    pasal = df[df["pasal"].notna()]
    assert list(pasal["pasal"]) == ["Pasal 1", "Pasal 2"]
    assert set(df["judul"]) == {"Peraturan KPU Nomor 99 Tahun 2030 tentang Kampanye contoh"}
    gabung = " ".join(df["teks"])
    assert "paling lambat 3 (tiga) hari" in gabung
    assert "Menimbang" not in gabung and "tanda tangan" not in gabung


def test_berkas_tanpa_pasal_ditolak():
    with pytest.raises(ValueError):
        buat_chunk("teks biasa tanpa penanda", "Peraturan KPU", 1, 2030, "x")


def test_rentang_baris_menyebut_halaman_kalau_menyambung():
    assert rentang_baris({"halaman_awal": 3, "halaman_akhir": 3, "baris_awal": 2, "baris_akhir": 9}) == "2-9"
    assert rentang_baris({"halaman_awal": 3, "halaman_akhir": 4, "baris_awal": 22, "baris_akhir": 13}) == "22 sampai halaman 4 baris 13"
