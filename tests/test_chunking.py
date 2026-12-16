"""Test chunking dengan unit sintetis kecil, supaya cepat dan tidak bergantung pada dataset penuh."""
import pandas as pd
import pytest

from src.chunking import chunk_dari_unit, teks_untuk_indeks, judul_pendek, rapikan

JUDUL = {"dok.pdf": {"jenis": "Peraturan KPU", "judul": "Peraturan KPU Nomor 1 Tahun 2020 tentang Contoh"}}


def unit(i, tipe, teks, pasal=None, ayat=None, bab="BAB I", tok=None, doc="dok.pdf"):
    return {"unit_id": i, "document_name": doc, "page_number": 1, "line_start": i, "line_end": i,
            "unit_type": tipe, "bab_marker": bab, "pasal_marker": pasal, "ayat_marker": ayat,
            "text_normalized": teks, "indobert_token_count": tok if tok is not None else len(teks.split())}


def bangun(daftar, **kw):
    return chunk_dari_unit(pd.DataFrame(daftar), JUDUL, **kw)


KALIMAT = "Setiap pemilih terdaftar berhak menggunakan hak pilihnya pada hari pemungutan suara di tempat yang ditentukan."


def test_satu_pasal_digabung_dari_beberapa_unit():
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"),
                 unit(2, "body", "(1) " + KALIMAT, "Pasal 1", "1"),
                 unit(3, "body", "(2) " + KALIMAT, "Pasal 1", "2")])
    assert len(df) == 1
    assert df.loc[0, "pasal"] == "Pasal 1"
    assert df.loc[0, "teks"].startswith("Pasal 1 (1)") and "(2)" in df.loc[0, "teks"]


def test_dua_pasal_menjadi_dua_chunk_dengan_id_unik():
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"), unit(2, "body", KALIMAT, "Pasal 1"),
                 unit(3, "heading_pasal", "Pasal 2", "Pasal 2"), unit(4, "body", KALIMAT, "Pasal 2")])
    assert list(df["pasal"]) == ["Pasal 1", "Pasal 2"]
    assert df["chunk_id"].is_unique


def test_judul_bab_tidak_masuk_sebagai_isi_pasal_sebelumnya():
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"), unit(2, "body", KALIMAT, "Pasal 1"),
                 unit(3, "heading_bab", "BAB II", None, bab="BAB II"),
                 unit(4, "body", "KETENTUAN UMUM", None, bab="BAB II"),
                 unit(5, "heading_pasal", "Pasal 2", "Pasal 2", bab="BAB II"),
                 unit(6, "body", KALIMAT, "Pasal 2", bab="BAB II")])
    assert len(df) == 2, "judul BAB tidak boleh jadi chunk sendiri"
    assert "KETENTUAN UMUM" not in df.loc[0, "teks"]
    assert "KETENTUAN UMUM" in df.loc[1, "bab"], "judul BAB disimpan sebagai konteks"


def test_judul_pasal_tidak_pernah_berdiri_sendiri_saat_dipecah():
    # unit pertama besar: dulu menyebabkan chunk berisi "Pasal 5" saja
    df = bangun([unit(1, "heading_pasal", "Pasal 5", "Pasal 5", tok=2),
                 unit(2, "body", "(1) " + KALIMAT, "Pasal 5", "1", tok=300),
                 unit(3, "body", "(2) " + KALIMAT, "Pasal 5", "2", tok=50)], max_token=256)
    assert not (df["teks"].str.strip() == "Pasal 5").any()
    assert df.loc[0, "teks"].startswith("Pasal 5")


def test_pasal_panjang_dipecah_di_batas_ayat():
    unit_ayat = [unit(2 + i, "body", f"({i + 1}) " + KALIMAT, "Pasal 7", str(i + 1), tok=100) for i in range(5)]
    df = bangun([unit(1, "heading_pasal", "Pasal 7", "Pasal 7", tok=2)] + unit_ayat, max_token=256)
    assert len(df) >= 2
    assert (df["n_token"] <= 256 + 100).all()
    assert df.loc[1:, "teks"].str.match(r"^\(\d\)").all(), "potongan lanjutan harus mulai di awal ayat"
    assert (df["pasal"] == "Pasal 7").all()


def test_satu_unit_raksasa_dipecah_di_batas_kalimat():
    besar = ". ".join(f"Kalimat nomor {i} berisi aturan yang cukup panjang untuk diuji" for i in range(60)) + "."
    df = bangun([unit(1, "heading_pasal", "Pasal 9", "Pasal 9", tok=2),
                 unit(2, "body", besar, "Pasal 9", tok=len(besar.split()) * 2)], max_token=100)
    assert len(df) > 2
    assert (df["n_token"] < 160).all()


def test_dokumen_tanpa_penanda_pasal_dipotong_per_jendela():
    isi = [unit(i, "body", KALIMAT, None, tok=80, doc="dok.pdf") for i in range(1, 8)]
    df = bangun(isi, max_token=200)
    assert set(df["jenis_chunk"]) == {"jendela"}
    assert df["pasal"].isna().all() and len(df) >= 3


@pytest.mark.parametrize("isi", ["Cukup jelas.", "Cukup jelas", "dihapus.", "dicabut"])
def test_pasal_tanpa_isi_sungguhan_tidak_diindeks(isi):
    df = bangun([unit(1, "heading_pasal", "Pasal 3", "Pasal 3"), unit(2, "body", isi, "Pasal 3")])
    assert bool(df.loc[0, "layak_indeks"]) is False


def test_pasal_dengan_isi_layak_diindeks():
    df = bangun([unit(1, "heading_pasal", "Pasal 3", "Pasal 3"), unit(2, "body", KALIMAT, "Pasal 3")])
    assert bool(df.loc[0, "layak_indeks"]) is True


def test_jejak_asal_halaman_dan_baris_tersimpan():
    df = bangun([unit(10, "heading_pasal", "Pasal 1", "Pasal 1"), unit(11, "body", KALIMAT, "Pasal 1")])
    assert df.loc[0, "halaman_awal"] == 1 and df.loc[0, "baris_awal"] == 10 and df.loc[0, "baris_akhir"] == 11
    assert df.loc[0, "dokumen"] == "dok.pdf"


def test_rapikan_menyambung_kata_terpotong_dan_merapatkan_spasi():
    assert rapikan("sungguh- sungguh  penting") == "sungguhsungguh penting"
    assert rapikan("  a   b ") == "a b"


def test_teks_indeks_menambahkan_label_pasal_pada_chunk_lanjutan():
    c = {"judul": "Peraturan KPU Nomor 1", "bab": "BAB I", "pasal": "Pasal 9", "teks": "(2) Dokumen persyaratan meliputi daftar."}
    assert "Pasal 9 (lanjutan)" in teks_untuk_indeks(c)
    c2 = dict(c, teks="Pasal 9 (1) Isi ayat satu.")
    assert "(lanjutan)" not in teks_untuk_indeks(c2)


def test_judul_pendek_memotong_di_batas_kata():
    j = judul_pendek("kata " * 100, maks=40)
    assert len(j) <= 45 and j.endswith("...")


def test_judul_dokumen_tak_dikenal_diisi_dari_nama_berkas(tmp_path):
    """Jenis 'TIDAK_DIKENAL' pernah tampil mentah di sumber jawaban."""
    from src.chunking import muat_judul
    pd.DataFrame([{"file_name": "KIP_NOMOR 1 TAHUN_2019.pdf", "title_block_type": "TIDAK_DIKENAL",
                   "number_from_title": None, "year_from_title": None, "number_from_filename": 1.0, "year_from_filename": 2019.0}]
                 ).to_csv(tmp_path / "documents.csv", index=False)
    pd.DataFrame([{"document_name": "KIP_NOMOR 1 TAHUN_2019.pdf", "relative_path": "data-source\\08-PERLEMBAGA\\KIP_NOMOR 1 TAHUN_2019.pdf"}]
                 ).to_csv(tmp_path / "units.csv", index=False)
    j = muat_judul(tmp_path)["KIP_NOMOR 1 TAHUN_2019.pdf"]["judul"]
    assert "TIDAK_DIKENAL" not in j and j.startswith("Peraturan Komisi Informasi Nomor 1 Tahun 2019")


# definisi (Pasal 1)
DEFINISI = ("Dalam Undang-Undang ini yang dimaksud dengan: 1. Pemilihan Umum adalah sarana kedaulatan rakyat untuk memilih wakil rakyat. "
            "2. Masa Tenang adalah masa yang tidak dapat digunakan untuk melakukan aktivitas Kampanye. "
            "3. Gakkumdu adalah pusat aktivitas penegakan hukum tindak pidana pemilu yang terdiri atas unsur Bawaslu. "
            "4. Pemilih adalah warga negara yang berhak memilih pada hari pemungutan suara di tempat yang ditentukan.")


def test_pasal_satu_dipecah_menjadi_satu_chunk_per_butir_definisi():
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"), unit(2, "body", DEFINISI, "Pasal 1", tok=80),
                 unit(3, "heading_pasal", "Pasal 2", "Pasal 2"), unit(4, "body", KALIMAT, "Pasal 2")])
    d = df[df["jenis_chunk"] == "definisi"]
    assert list(d["pasal"]) == ["Pasal 1 butir 1", "Pasal 1 butir 2", "Pasal 1 butir 3", "Pasal 1 butir 4"]
    assert d.iloc[1]["teks"].startswith("Pasal 1 butir 2 Masa Tenang adalah")
    assert "Gakkumdu" not in d.iloc[1]["teks"], "butir tidak boleh menelan butir sesudahnya"


def test_id_chunk_lain_tidak_bergeser_setelah_definisi_dipecah():
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"), unit(2, "body", DEFINISI, "Pasal 1", tok=80),
                 unit(3, "heading_pasal", "Pasal 2", "Pasal 2"), unit(4, "body", KALIMAT, "Pasal 2")])
    assert df[df["pasal"] == "Pasal 2"]["chunk_id"].iloc[0] == "dok#0002"
    assert all(i.startswith("dok#0001-b") for i in df[df["jenis_chunk"] == "definisi"]["chunk_id"])


def test_nomor_di_dalam_kalimat_tidak_dianggap_butir_baru():
    teks = ("Dalam Peraturan ini yang dimaksud dengan: 1. Sengketa adalah perselisihan menurut Peraturan Nomor 12. Dalam hal tertentu diatur lain. "
            "2. Pemohon adalah pihak yang mengajukan permohonan. 3. Termohon adalah pihak yang dimohonkan penyelesaian.")
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"), unit(2, "body", teks, "Pasal 1", tok=60)])
    assert len(df[df["jenis_chunk"] == "definisi"]) == 3


def test_pasal_satu_tanpa_butir_bernomor_tidak_dipecah():
    df = bangun([unit(1, "heading_pasal", "Pasal 1", "Pasal 1"), unit(2, "body", KALIMAT, "Pasal 1")])
    assert list(df["jenis_chunk"]) == ["pasal"]
