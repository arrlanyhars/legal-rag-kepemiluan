"""Test alur RAG dengan retriever palsu (tanpa model besar), jadi cepat."""
import pandas as pd
import pytest

from src.rag import RAG, Konfigurasi, TEKS_FALLBACK


class RetrieverPalsu:
    """Meniru antarmuka Retriever. Skor dense dan rerank diatur manual."""

    def __init__(self, skor_dense, skor_rerank=None):
        self.chunks = pd.DataFrame([
            {"chunk_id": f"d#{i}", "judul": "Peraturan KPU Nomor 1 Tahun 2020 tentang Contoh", "pasal": f"Pasal {i}",
             "bab": "BAB I", "teks": f"Pasal {i} Isi ketentuan nomor {i} yang cukup panjang untuk diuji.",
             "halaman_awal": i, "baris_awal": 1, "baris_akhir": 5, "dokumen": "d.pdf"} for i in range(5)])
        self._d, self._r = skor_dense, skor_rerank
        self.dipanggil = []

    def cari_dense(self, q, nama, k):
        self.dipanggil.append("dense")
        return sorted(self._d.items(), key=lambda t: -t[1])[:k]

    def cari_bm25(self, q, k):
        self.dipanggil.append("bm25")
        return [(i, 1.0) for i in range(k)][:5]

    @staticmethod
    def rrf(daftar, k=60):
        skor = {}
        for d in daftar:
            for r, i in enumerate(d, 1):
                skor[i] = skor.get(i, 0) + 1 / (k + r)
        return sorted(skor, key=lambda i: -skor[i])

    def rerank(self, q, kandidat, nama):
        self.dipanggil.append("rerank")
        return sorted([(i, self._r[i]) for i in kandidat], key=lambda t: -t[1])


SKOR = {0: 0.80, 1: 0.70, 2: 0.60, 3: 0.50, 4: 0.40}


def test_pertanyaan_kosong_langsung_fallback_tanpa_memanggil_retriever():
    r = RetrieverPalsu(SKOR)
    h = RAG(r).jawab("   ")
    assert h.fallback and h.jawaban == TEKS_FALLBACK and r.dipanggil == []


def test_skor_di_bawah_ambang_menghasilkan_fallback_tapi_sumber_tetap_dilaporkan():
    h = RAG(RetrieverPalsu(SKOR), Konfigurasi(ambang=0.9, sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert h.fallback is True and h.jawaban == TEKS_FALLBACK
    assert h.sumber, "sumber kandidat tetap dikirim untuk keperluan debug"


def test_skor_di_atas_ambang_menjawab_dengan_pasal_teratas_dan_sitasi():
    h = RAG(RetrieverPalsu(SKOR), Konfigurasi(ambang=0.5, sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert h.fallback is False
    assert h.sumber[0]["pasal"] == "Pasal 0"
    assert "Pasal 0" in h.jawaban and "Isi ketentuan nomor 0" in h.jawaban


def test_top_k_membatasi_jumlah_sumber_dan_ketentuan_terkait_disebut():
    h = RAG(RetrieverPalsu(SKOR), Konfigurasi(top_k=3, sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert len(h.sumber) == 3 and "Ketentuan terkait" in h.jawaban and "Pasal 1" in h.jawaban


def test_rerank_mengubah_urutan_dan_memakai_skornya_sebagai_keyakinan():
    skor_rerank = {0: -2.0, 1: 5.0, 2: 0.0, 3: 0.0, 4: 0.0}
    h = RAG(RetrieverPalsu(SKOR, skor_rerank), Konfigurasi(reranker="x", ambang=1.0, sumber_skor="rerank")).jawab("tanya")
    assert h.sumber[0]["pasal"] == "Pasal 1" and h.keyakinan == pytest.approx(5.0) and not h.fallback


def test_hybrid_memanggil_dense_dan_bm25_sedangkan_dense_saja_tidak():
    r1 = RetrieverPalsu(SKOR)
    RAG(r1, Konfigurasi(gunakan_bm25=True, sumber_skor="dense")).jawab("tanya")
    r2 = RetrieverPalsu(SKOR)
    RAG(r2, Konfigurasi(gunakan_bm25=False, sumber_skor="dense")).jawab("tanya")
    assert "bm25" in r1.dipanggil and "bm25" not in r2.dipanggil


def test_jawaban_ekstraktif_dipotong_tapi_tidak_memotong_di_tengah_kata():
    r = RetrieverPalsu(SKOR)
    r.chunks.loc[0, "teks"] = "Pasal 0 " + "kata " * 400
    h = RAG(r, Konfigurasi(sumber_skor="dense", gunakan_bm25=False, maks_karakter=100)).jawab("tanya")
    assert h.jawaban.count("kata") < 40 and "..." in h.jawaban


def test_latency_dilaporkan_per_tahap():
    h = RAG(RetrieverPalsu(SKOR, {i: 1.0 for i in range(5)}), Konfigurasi(reranker="x")).jawab("tanya")
    assert {"retrieval", "rerank", "total"} <= set(h.latency_ms)


# pemeriksaan jawaban LLM
import httpx
from src.generator import GeneratorAPI, periksa, susun_prompt

SUMBER = [{"pasal": "Pasal 35", "teks": "Pasal 35 (2) Kampanye dilakukan selama 30 (tigapuluh) hari dan berakhir 3 (tiga) hari sebelum hari pemungutan suara."}]


def test_periksa_menerima_jawaban_yang_setia_pada_sumber():
    ok, alasan = periksa("Kampanye berlangsung 30 hari dan berakhir 3 hari sebelum pemungutan suara (Pasal 35).", SUMBER)
    assert ok, alasan


def test_periksa_menolak_angka_yang_tidak_ada_di_sumber():
    ok, alasan = periksa("Kampanye berlangsung 45 hari (Pasal 35).", SUMBER)
    assert not ok and "45" in alasan


def test_periksa_menolak_pasal_yang_tidak_ada_di_sumber():
    ok, alasan = periksa("Kampanye berlangsung 30 hari (Pasal 99).", SUMBER)
    assert not ok and "99" in alasan


def test_periksa_menolak_jawaban_tanpa_sumber():
    ok, alasan = periksa("Kampanye berlangsung 30 hari.", SUMBER)
    assert not ok and "sumber" in alasan


def test_periksa_menerima_jawaban_tidak_ditemukan():
    assert periksa("Tidak ditemukan di ketentuan yang tersedia.", SUMBER)[0]


def test_jawaban_llm_yang_gagal_periksa_diganti_jawaban_ekstraktif():
    class GenBohong:
        def jawab(self, q, sumber):
            return "Kampanye 99 hari (Pasal 77)."
    r = RetrieverPalsu(SKOR)
    h = RAG(r, Konfigurasi(sumber_skor="dense", gunakan_bm25=False), generator=GenBohong()).jawab("tanya", mode="llm")
    assert h.ditolak_llm and "99" not in h.jawaban and "Pasal 0" in h.jawaban


def test_llm_yang_menyerah_padahal_retrieval_yakin_diganti_jawaban_ekstraktif():
    class GenMenyerah:
        def jawab(self, q, sumber):
            return "Tidak ditemukan di ketentuan yang tersedia."
    h = RAG(RetrieverPalsu(SKOR), Konfigurasi(sumber_skor="dense", gunakan_bm25=False), generator=GenMenyerah()).jawab("tanya", mode="llm")
    assert "retrieval yakin" in h.ditolak_llm and "Pasal 0" in h.jawaban and h.fallback is False


# peringatan peraturan lebih baru
from src.rag import tahun_dari_judul


def test_tahun_dari_judul():
    assert tahun_dari_judul("Undang-Undang Nomor 23 Tahun 2003 tentang Pemilihan umum") == 2003
    assert tahun_dari_judul("UUD 1945") is None and tahun_dari_judul(None) is None


def _retriever_dua_tahun():
    r = RetrieverPalsu(SKOR)
    r.chunks.loc[0, "judul"] = "Undang-Undang Nomor 23 Tahun 2003 tentang Pemilu"
    r.chunks.loc[1, "judul"] = "Undang-Undang Nomor 7 Tahun 2017 tentang Pemilu"
    r.chunks.loc[2:, "judul"] = "Undang-Undang Nomor 1 Tahun 2001 tentang Pemilu"      # lebih lama dari keduanya
    return r


def test_ada_peringatan_kalau_sumber_utama_lebih_lama_dari_sumber_lain():
    h = RAG(_retriever_dua_tahun(), Konfigurasi(sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert h.sumber[0]["tahun"] == 2003 and "Perhatian" in h.jawaban and "2017" in h.jawaban


def test_tidak_ada_peringatan_kalau_sumber_utama_sudah_yang_terbaru():
    r = _retriever_dua_tahun()
    r.chunks.loc[0, "judul"], r.chunks.loc[1, "judul"] = r.chunks.loc[1, "judul"], r.chunks.loc[0, "judul"]
    h = RAG(r, Konfigurasi(sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert "Perhatian" not in h.jawaban


def test_sumber_dengan_kolom_kosong_bisa_diserialisasi_ke_json():
    """BAB atau Pasal kosong (NaN) pernah bikin respons API gagal."""
    import json
    r = RetrieverPalsu(SKOR)
    r.chunks["bab"] = float("nan")
    r.chunks["pasal"] = float("nan")
    h = RAG(r, Konfigurasi(ambang=99.0, sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert h.fallback
    json.dumps(h.sumber, allow_nan=False)           # tidak boleh melempar ValueError
    assert h.sumber[0]["bab"] is None


# perluasan istilah sehari-hari
from src.rag import perluas_istilah


def test_kata_sehari_hari_diperluas_dengan_istilah_resmi_tanpa_menghapus_kata_asli():
    q = perluas_istilah("Pencoblosan dilakukan pada hari apa?")
    assert q.startswith("Pencoblosan dilakukan pada hari apa?") and "pemungutan suara" in q


def test_pertanyaan_tanpa_kata_sehari_hari_tidak_berubah():
    q = "Berapa lama masa kampanye pemilu presiden?"
    assert perluas_istilah(q) == q


def test_istilah_hanya_dicocokkan_sebagai_kata_utuh():
    assert perluas_istilah("Apa itu adopsi anak?") == "Apa itu adopsi anak?"        # 'dpt' bukan bagian dari 'adopsi'
    assert "daftar pemilih tetap" in perluas_istilah("Siapa yang masuk DPT?")


def test_tidak_menambah_jika_istilah_resmi_sudah_ada_di_pertanyaan():
    q = "Apa itu DPT atau daftar pemilih tetap?"
    assert perluas_istilah(q) == q


def test_periksa_menerima_tahun_peraturan_dari_judul():
    sumber = [{"pasal": "Pasal 35", "teks": "Pasal 35 Kampanye selama 30 hari.", "judul": "UU Nomor 23 Tahun 2003"}]
    assert periksa("Kampanye selama 30 hari (Pasal 35, UU Nomor 23 Tahun 2003).", sumber)[0]


def test_galat_api_llm_diganti_jawaban_ekstraktif_dan_tercatat_alasannya():
    class GenRusak:
        def jawab(self, q, s):
            raise TimeoutError("lama")

    h = RAG(RetrieverPalsu(SKOR), Konfigurasi(sumber_skor="dense", gunakan_bm25=False), generator=GenRusak()).jawab("tanya", mode="llm")
    assert h.ditolak_llm == "galat LLM: TimeoutError" and h.mode == "ekstraktif" and "Pasal 0" in h.jawaban


@pytest.mark.parametrize("penyedia,balasan", [
    ("gemini", {"candidates": [{"content": {"parts": [{"text": "pikir", "thought": True}, {"text": "Jawab (Pasal 1)."}]}}]}),
    ("openai", {"choices": [{"message": {"content": "Jawab (Pasal 1)."}}]}),
    ("sumopod", {"choices": [{"message": {"content": "Jawab (Pasal 1)."}}]}),
])
def test_generator_api_membaca_balasan_dan_tidak_menaruh_kunci_di_url(penyedia, balasan):
    dilihat = {}

    def tangani(req):
        dilihat["url"], dilihat["header"] = str(req.url), dict(req.headers)
        return httpx.Response(200, json=balasan)

    gen = GeneratorAPI(penyedia, "kunci-uji", klien=httpx.Client(transport=httpx.MockTransport(tangani)))
    assert gen.jawab("tanya", [{"judul": "J", "pasal": "Pasal 1", "teks": "Pasal 1 isi"}]) == "Jawab (Pasal 1)."
    assert "kunci-uji" not in dilihat["url"] and "kunci-uji" in " ".join(dilihat["header"].values())
    if penyedia == "sumopod":
        assert dilihat["url"] == "https://ai.sumopod.com/v1/chat/completions"


def test_peringatan_lebih_baru_juga_muncul_di_jawaban_llm():
    class Gen:
        def jawab(self, q, s):
            return "Isi ketentuan (Pasal 0)."
    h = RAG(_retriever_dua_tahun(), Konfigurasi(sumber_skor="dense", gunakan_bm25=False), generator=Gen()).jawab("tanya", mode="llm")
    assert h.mode == "llm" and h.jawaban.startswith("Isi ketentuan") and "Perhatian" in h.jawaban and "2017" in h.jawaban


def test_sumber_tanpa_nomor_pasal_tidak_menulis_none():
    r = RetrieverPalsu(SKOR)
    r.chunks["pasal"] = None
    h = RAG(r, Konfigurasi(sumber_skor="dense", gunakan_bm25=False)).jawab("tanya")
    assert "None" not in h.jawaban and "Isi ketentuan nomor 0" in h.jawaban
    assert "None" not in susun_prompt("tanya", h.sumber)


def test_periksa_menolak_pasal_tanpa_nomor():
    ok, alasan = periksa("Pemilu lima tahun sekali (Pasal 35) juga (Pasal TAP MPR Tahun 1998).", SUMBER)
    assert not ok and "tanpa nomor" in alasan
