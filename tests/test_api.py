"""Test API dengan RAG palsu, jadi tidak memuat model besar."""
import json

import pytest
from fastapi.testclient import TestClient

import src.api as api
from src.rag import Hasil


class RAGPalsu:
    def __init__(self, galat=False):
        self.galat = galat

    def jawab(self, q, mode="ekstraktif"):
        if self.galat:
            raise RuntimeError("rusak")
        if "nasi goreng" in q:
            return Hasil("Maaf, tidak ditemukan.", True, 0.5, [{"chunk_id": "x#1"}], {"total": 1.0})
        return Hasil("Menurut Contoh, Pasal 1: isi.", False, 7.0,
                     [{"chunk_id": "x#1", "judul": "J", "pasal": "Pasal 1", "bab": None, "halaman": 2, "baris": "1-3",
                       "skor": 7.0, "teks": "Pasal 1 isi", "dokumen": "d.pdf"}], {"total": 12.0, "retrieval": 5.0})


@pytest.fixture
def klien(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG", tmp_path / "log.jsonl")
    with TestClient(api.buat_app(lambda: RAGPalsu())) as c:
        c.log = tmp_path / "log.jsonl"
        yield c


def test_health_menyatakan_siap(klien):
    assert klien.get("/health").json() == {"status": "ok", "siap": True}


def test_tanya_mengembalikan_jawaban_sumber_dan_peringatan(klien):
    d = klien.post("/tanya", json={"pertanyaan": "Berapa lama kampanye?"}).json()
    assert d["fallback"] is False and d["sumber"][0]["pasal"] == "Pasal 1" and "bukan nasihat hukum" in d["peringatan"]
    assert "dokumen" not in d["sumber"][0], "nama berkas internal tidak ikut dikirim"


def test_pertanyaan_di_luar_topik_ditandai_fallback(klien):
    assert klien.post("/tanya", json={"pertanyaan": "cara membuat nasi goreng"}).json()["fallback"] is True


@pytest.mark.parametrize("badan", [{"pertanyaan": ""}, {"pertanyaan": "   "}, {"pertanyaan": "x" * 501}, {}, {"pertanyaan": "a", "mode": "aneh"}])
def test_input_tidak_valid_ditolak_dengan_422(klien, badan):
    assert klien.post("/tanya", json=badan).status_code == 422


def test_setiap_permintaan_dicatat_ke_log(klien):
    klien.post("/tanya", json={"pertanyaan": "Berapa lama kampanye?"})
    baris = [json.loads(x) for x in klien.log.read_text().splitlines()]
    assert baris[0]["status"] == "ok" and baris[0]["fallback"] is False and baris[0]["latency_ms"] >= 0


def test_umpan_balik_dicatat(klien):
    rid = klien.post("/tanya", json={"pertanyaan": "Berapa lama kampanye?"}).json()["id"]
    assert klien.post("/umpan-balik", json={"id": rid, "benar": True}).json() == {"tercatat": True}
    assert json.loads(klien.log.read_text().splitlines()[-1])["status"] == "umpan_balik"


def test_galat_internal_menghasilkan_500_tanpa_membocorkan_detail_dan_tercatat(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LOG", tmp_path / "log.jsonl")
    with TestClient(api.buat_app(lambda: RAGPalsu(galat=True))) as c:
        r = c.post("/tanya", json={"pertanyaan": "tanya"})
    assert r.status_code == 500 and "rusak" not in r.text
    assert json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])["status"] == "error"


def test_beranda_menyajikan_halaman_web(klien):
    r = klien.get("/")
    assert r.status_code == 200 and "Asisten Regulasi Kepemiluan" in r.text


def test_info_menyatakan_llm_belum_aktif_tanpa_generator(klien):
    assert klien.get("/info").json() == {"llm": False, "model": None}
