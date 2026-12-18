#!/usr/bin/env python3
"""Rakit README.md, docs/EVALUASI.md, docs/MODEL_CARD.md, dan docs/analisis_kesalahan_dev.md dari hasil evaluasi.

Angka diambil dari berkas di reports/, teks penjelasannya ada di sini.

    bash scripts/evaluasi_lengkap.sh && python scripts/buat_dokumen.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

R = ROOT / "reports"


def js(nama):
    p = R / nama
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def md(df, index=True):
    return df.to_markdown(index=index)


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def muat():
    d = {
        "ret": pd.read_csv(R / "retrieval_dev.csv", index_col=0),
        "rer": pd.read_csv(R / "rerank_dev.csv", index_col=0),
        "fin": js("pipeline_dev_ekstraktif.json"),
        "hyb": js("pipeline_dev_ekstraktif_hybrid.json"),
        "llm": js("pipeline_dev_llm.json"),
        "api": js("pipeline_dev_llm_gpt-6-luna.json"),
        "amb": js("ambang.json"),
        "mon": js("monitoring_simulasi.json"),
        "uji": js("pipeline_uji_ekstraktif.json"),
        "uji_hyb": js("pipeline_uji_ekstraktif_hybrid.json"),
        "val": js("validasi_set_uji.json"),
        "ch": pd.read_json(ROOT / "data" / "processed" / "chunks.jsonl", lines=True),
        "det": pd.read_csv(R / "pipeline_dev_ekstraktif_detail.csv"),
        "dev": pd.read_json(ROOT / "data" / "eval" / "dev_set.jsonl", lines=True),
    }
    return d


def tabel_metode(d):
    ret, rer = d["ret"], d["rer"]
    baris = []
    nama = {"bm25": "BM25 saja", "dense paraphrase-multilingual-MiniLM-L12-v2": "Embedding MiniLM (model Task 07)",
            "hybrid (rrf) paraphrase-multilingual-MiniLM-L12-v2": "Hybrid MiniLM + BM25",
            "dense multilingual-e5-base": "Embedding e5-base saja", "hybrid (rrf) multilingual-e5-base": "Hybrid e5-base + BM25"}
    for k, v in ret.iterrows():
        baris.append([nama.get(k, k), v["Hit@1"], v["Hit@3"], v["Hit@5"], v["Hit@10"], v["MRR"]])
    for k, v in rer.iterrows():
        n = "e5-base lalu rerank" if k.startswith("dense") else "Hybrid e5 + BM25 lalu rerank"
        baris.append([n + " (mmarco)", v["Hit@1"], v["Hit@3"], v["Hit@5"], v["Hit@10"], v["MRR"]])
    return pd.DataFrame(baris, columns=["Metode", "Hit@1", "Hit@3", "Hit@5", "Hit@10", "MRR"])


def ringkas_llm(d):
    det = pd.read_csv(R / "pipeline_dev_llm_detail.csv")
    jwb = det[det["dapat_dijawab"] & ~det["fallback"]]
    dibuang = float(jwb["llm_ditolak"].astype(bool).mean()) if "llm_ditolak" in jwb else None
    return len(jwb), dibuang


def bagian_llm(d):
    a, f = d["api"], d["fin"]
    det = pd.read_csv(R / "pipeline_dev_llm_gpt-6-luna_detail.csv")
    jwb = det[~det["fallback"]]
    alasan = jwb["llm_alasan"].dropna().astype(str)
    n_galat = int(alasan.str.startswith("galat").sum())
    t = pd.DataFrame({"Kutipan langsung": [f["Hit@3"], f["akurasi_sitasi"], f["fallback_keliru_pada_yang_dapat_dijawab"], f["latency_ms"]["total"]["p50"]],
                      f"LLM ({a['model_llm']})": [a["Hit@3"], a["akurasi_sitasi"], a["fallback_keliru_pada_yang_dapat_dijawab"], a["latency_ms"]["total"]["p50"]]},
                     index=["Hit@3", "Akurasi sitasi", "Sah ditolak keliru", "Latency median (ms)"]).round(3)
    return f"""{md(t)}

Cara mencari Pasalnya sama, jadi tiga angka pertama tidak berubah. Dari {len(jwb)} jawaban, {len(alasan)} diganti kutipan langsung:
{len(alasan) - n_galat} tidak lolos pemeriksaan dan {n_galat} karena API gagal.

Kami juga sempat mencoba Gemini (gemini-3.5-flash-lite) di set dev yang sama: Hit@3 dan akurasi sitasi sama, 5 dari 65 jawaban diganti kutipan langsung.

Pemeriksaan hanya mencocokkan nomor Pasal dan angka, tidak memeriksa makna. Waktu uji coba awal, model pernah menulis kampanye berlangsung
"selama 25 hari" padahal di peraturan tertulis "sejak 25 hari setelah penetapan daftar calon tetap", dan itu lolos. Prompt sudah kami perbaiki
untuk kasus tersebut, tapi ketepatan isi jawaban belum dievaluasi menyeluruh. Sumber asli tetap ditampilkan di bawah jawaban."""


def kolom_eval(j):
    pa = j.get("per_asal", {})
    return {
        "Hit@1": j["Hit@1"], "Hit@3": j["Hit@3"], "Akurasi sitasi": j["akurasi_sitasi"],
        "Akurasi sitasi (dengan Pasal kembar)": j["akurasi_sitasi_dengan_pasal_kembar"],
        "Recall kata kunci jawaban": j["recall_jawaban_rata2"],
        "Di luar topik ditolak benar": j["fallback_benar_di_luar_topik"],
        "Pertanyaan sah ditolak keliru": j["fallback_keliru_pada_yang_dapat_dijawab"],
        "Latency median (ms)": j["latency_ms"]["total"]["p50"], "Latency p95 (ms)": j["latency_ms"]["total"]["p95"],
    }, pa


def tabel_jenis(pa):
    t = pd.DataFrame(pa).T.rename(columns={"n": "Jumlah", "akurasi_sitasi": "Akurasi sitasi", "akurasi_sitasi_dengan_pasal_kembar": "Sitasi (Pasal kembar)",
                                           "fallback_keliru": "Ditolak keliru", "fakta_muncul_di_top3": "Fakta ada di top-3"})
    t.index = ["Ditulis dari teks Pasal", "Gaya awam (pendek, kata sehari-hari)"][:len(t)]
    return t.round(3).astype(object).where(t.notna(), "-")


def bagian_uji(d):
    u = d["uji"]
    if not u:
        return ("Set uji belum tersedia. Pertanyaannya ditulis anggota kelompok lewat "
                "`lembar_kerja/Lembar_Kerja_Evaluasi_Legal_RAG.xlsx`. Setelah terisi: "
                "`python scripts/muat_set_uji.py <berkas>` lalu `python scripts/eval_pipeline.py uji`. "
                "Tabel ini akan diperbarui oleh `scripts/buat_dokumen.py`.")
    k, _ = kolom_eval(u)
    t = pd.DataFrame({"Set uji": k}).round(3)
    teks = md(t) + f"\n\nJumlah: {u['n_dapat_dijawab']} pertanyaan yang bisa dijawab dan {u['n_di_luar_topik']} di luar topik. " \
        "Set ini tidak dipakai untuk menyetel apa pun. Angkanya lebih rendah dari set dev: set dev ikut dipakai menyetel, " \
        "dan banyak pertanyaan di set uji memakai bahasa sehari-hari, yang memang kelemahan sistem ini."
    if d["val"] and d["val"].get("peringatan"):
        teks += f"\n\nPeringatan kualitas set uji: {len(d['val']['peringatan'])} (lihat `reports/validasi_set_uji.json`)."
    return teks


# ====================================================================================== README
def tabel_hasil(d):
    """Satu tabel ringkas: set dev, dan set uji kalau sudah ada."""
    kd, _ = kolom_eval(d["fin"])
    kolom = {"Set dev": kd}
    if d["uji"]:
        kolom["Set uji"] = kolom_eval(d["uji"])[0]
    baris = ["Hit@1", "Hit@3", "Akurasi sitasi", "Di luar topik ditolak benar", "Pertanyaan sah ditolak keliru", "Latency median (ms)"]
    return pd.DataFrame(kolom).loc[baris].round(3)


def buat_readme(d):
    fin, amb, ch = d["fin"], d["amb"], d["ch"]
    n_ch, n_idx, n_doc = len(ch), int(ch["layak_indeks"].sum()), ch["dokumen"].nunique()
    n_def = int((ch["jenis_chunk"] == "definisi").sum())
    uji = d["uji"]
    catatan_uji = (f"Set uji ({uji['n_dapat_dijawab']} pertanyaan yang bisa dijawab dan {uji['n_di_luar_topik']} di luar topik) tidak dipakai untuk menyetel, "
                   "jadi angkanya lebih rendah dan lebih mendekati kenyataan. Set dev ikut dipakai untuk memilih metode dan ambang."
                   if uji else "Set uji belum ada, jadi angka ini belum bebas dari penyetelan.")
    teks = f"""# Asisten Regulasi Kepemiluan (Legal RAG)

Tanya jawab seputar peraturan kepemiluan Indonesia. Pertanyaan dicocokkan ke Pasal di {n_doc} peraturan (1945 sampai 2024),
lalu Pasalnya ditampilkan lengkap dengan nama peraturan, halaman, dan baris. Jawabannya juga bisa diringkas dengan LLM (lewat SumoPod AI, OpenAI, atau Gemini).
Pertanyaan di luar cakupan tidak dijawab. Alat ini untuk membantu mencari, bukan nasihat hukum.

Final project bootcamp, use case: *Indonesian Legal RAG Assistant*.

![Jawaban](docs/gambar/ui_jawaban.jpg)

## Tim

- A. Maulani
- Fahrul R.
- Gilang A. H.
- Karenza B.
- Putri Azzahra

## Cara kerja

```
pertanyaan
  -> perluasan istilah sehari-hari (pencoblosan -> pemungutan suara)
  -> embedding multilingual-e5-base: 30 kandidat Pasal dari {n_idx} chunk
  -> rerank cross-encoder -> skor
  -> skor di bawah {amb["ambang"]}: tidak dijawab
  -> selain itu: tampilkan Pasal teratas (atau ringkasannya), sumbernya, dan peringatan kalau ada peraturan lebih baru
```

Teks peraturan digabung lagi per Pasal ({n_ch} chunk). Pasal yang panjang dipecah di batas ayat, dan Pasal 1 dipecah per butir definisi ({n_def} butir).
Ambang {amb["ambang"]} dipilih dari skor rerank di set dev (indeks Youden). Perbandingan metode dan hasil lengkapnya ada di [docs/EVALUASI.md](docs/EVALUASI.md).

## Data

Al Qausar, M. J., Prabowo, H., Arifin, Y., & Isa, S. *Indonesian legislation as data: 90,588 norm units extracted from 378 official
regulatory PDFs (1945-2024) with resolvable provenance records.* Mendeley Data, V1, 2026. DOI 10.17632/8wpjvhh7g2.1. Lisensi CC BY 4.0.
Datanya diunduh otomatis oleh `scripts/siapkan_data.py`.

## Hasil

{md(tabel_hasil(d))}

{catatan_uji} Hasilnya bagus kalau pertanyaan memakai istilah yang mirip peraturan. Untuk pertanyaan pendek dengan bahasa sehari-hari
hasilnya jauh lebih rendah.

Detail: [docs/EVALUASI.md](docs/EVALUASI.md), [docs/analisis_kesalahan_dev.md](docs/analisis_kesalahan_dev.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md), [docs/INFRA.md](docs/INFRA.md) (server, penyimpanan data, cara menambah peraturan).

## Cara menjalankan

Python 3.12 atau 3.13 (macOS atau Linux), tanpa GPU.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/siapkan_data.py                # unduh dataset dan bangun chunk
.venv/bin/python -m uvicorn src.api:app --port 8000     # lalu buka http://localhost:8000
.venv/bin/python -m pytest tests -q                     # tes
```

Pertama kali, embedding dihitung dulu (sekitar 5 menit di MacBook Pro RAM 64 GB) dan disimpan di `data/processed/`.

Untuk mode LLM, salin `.env.example` menjadi `.env` lalu isi `SUMOPOD_API_KEY` dan `LLM_PENYEDIA=sumopod` (atau `OPENAI_API_KEY` dengan `openai`, atau `GEMINI_API_KEY` dengan `gemini`).
Berkas `.env` tidak ikut ke GitHub. Kalau memakai Gemini paket gratis, isi pertanyaan dipakai Google untuk memperbaiki produknya.

Versi Google Colab ada di `colab/Legal_RAG_Colab.ipynb` (hanya kutipan langsung, tanpa mode LLM).

## Keterbatasan

- Pertanyaan pendek atau berbahasa sehari-hari sering ditolak walau jawabannya ada.
- Peraturan lama dan baru bisa mengatur hal yang sama dengan angka berbeda. Sistem memberi peringatan kalau ada sumber yang lebih baru, tapi tidak
  menentukan mana yang berlaku karena dataset tidak punya status berlaku.
- Kadang topiknya benar tapi lembaga atau tingkatnya salah (KPU atau Bawaslu, kecamatan atau kabupaten).
- Cakupannya {n_doc} peraturan, kebanyakan aturan KPU dan Bawaslu. Peraturan terbaru bisa belum ada.
- Pemeriksaan jawaban LLM hanya mencocokkan nomor Pasal dan angka, tidak memeriksa makna.
- Set dev kecil ({fin["n_dapat_dijawab"] + fin["n_di_luar_topik"]} pertanyaan) dan pertanyaan serta jawaban acuannya dibuat dengan LLM dan belum diperiksa manual.
"""
    (ROOT / "README.md").write_text(teks, encoding="utf-8")


# ====================================================================================== EVALUASI
def buat_evaluasi(d):
    fin, hyb, amb, mon = d["fin"], d["hyb"], d["amb"], d["mon"]
    k, pa = kolom_eval(fin)
    llm_n, llm_buang = ringkas_llm(d)
    m1, m2 = mon["minggu_1"], mon["minggu_2"]
    ab = pd.DataFrame({"dense + rerank (final)": [fin["Hit@1"], fin["Hit@3"], fin["akurasi_sitasi"], fin["fallback_keliru_pada_yang_dapat_dijawab"], fin["latency_ms"]["retrieval"]["p50"]],
                       "hybrid + rerank": [hyb["Hit@1"], hyb["Hit@3"], hyb["akurasi_sitasi"], hyb["fallback_keliru_pada_yang_dapat_dijawab"], hyb["latency_ms"]["retrieval"]["p50"]]},
                      index=["Hit@1", "Hit@3", "Akurasi sitasi", "Sah ditolak keliru", "Latency retrieval median (ms)"]).round(3)
    teks = f"""# Evaluasi

Hit@k artinya Pasal acuan muncul di k hasil teratas. Akurasi sitasi artinya sistem menjawab dan Pasal acuan ada di sumber yang dikutip.

## Set dev

{fin["n_dapat_dijawab"]} pertanyaan yang jawabannya ada di data dan {fin["n_di_luar_topik"]} di luar topik. Set ini ikut dipakai untuk memilih metode dan ambang.

{md(pd.DataFrame({"Set dev (gabungan)": k}).round(3))}

Menurut jenis pertanyaan:

{md(tabel_jenis(pa))}

## Set uji

{bagian_uji(d)}

## Perbandingan metode

{md(tabel_metode(d), index=False)}

- MiniLM dari Task 07 jauh tertinggal. Model itu hanya membaca sekitar 128 token per chunk dan kurang cocok untuk bahasa hukum.
- Kenaikan terbesar datang dari rerank, terutama di Hit@1 dan Hit@3.
- Menambah BM25 (hybrid) tidak membantu setelah rerank. Perbandingan dengan ambang masing-masing:

{md(ab)}

  Selisihnya cuma satu atau dua pertanyaan, jadi kami pilih yang lebih sederhana, yaitu dense + rerank.
- Kami sempat mencoba meringkas dengan model lokal Qwen2.5-1.5B. Dari {llm_n} jawaban, {pct(llm_buang)} tidak lolos pemeriksaan (angka atau Pasal
  tidak ada di sumber, atau model bilang tidak tahu) dan waktunya jadi beberapa detik, jadi tidak kami pakai. Percobaan ini memakai 56 pertanyaan
  dev awal dengan konfigurasi hybrid.
- Ambang {amb["ambang"]} dipilih dengan indeks Youden pada skor rerank (AUC {amb["auc"]}): {pct(amb["tpr_dapat_dijawab"], 1)} pertanyaan sah dijawab dan
  {pct(amb["tnr_di_luar_topik"])} pertanyaan di luar topik ditolak di set dev. Kalau ambangnya diturunkan supaya pertanyaan awam lolos, pertanyaan di luar topik ikut lolos.

## Mode LLM

{bagian_llm(d)}

## Pemantauan

Setiap permintaan ke API dicatat di `logs/permintaan.jsonl` (waktu, id, panjang pertanyaan, fallback, keyakinan, latency, sumber teratas, umpan balik).
`python scripts/laporan_monitoring.py` meringkas log dan memberi alarm kalau error rate lebih dari 1%, p95 latency lebih dari 2000 ms, fallback rate lebih dari 35%,
lebih dari 30% umpan balik "tidak membantu", atau keyakinan median turun lebih dari 25% dari set dev.

Simulasi dua minggu (`scripts/simulasi_trafik.py`, trafik buatan, bukan pengguna sungguhan): minggu 1 normal ({m1["permintaan"]} permintaan, fallback {pct(m1["fallback_rate"])},
p95 {m1["latency_p95_ms"]} ms, tanpa alarm). Di minggu 2 pertanyaan bergeser ke hal yang tidak ada di data ({m2["permintaan"]} permintaan): fallback naik ke {pct(m2["fallback_rate"])}
dan keyakinan median turun ke {m2["keyakinan_median"]}, sehingga {len(m2["alarm"])} alarm menyala.

## Isi folder

```
src/        kode sistem: chunking, retrieval, alur RAG, tag topik, generator LLM, API
web/        halaman web
scripts/    evaluasi, kalibrasi ambang, pemantauan, simulasi, pembuat dokumen
tests/      {len(list((ROOT / "tests").glob("test_*.py")))} berkas tes
notebooks/  demo end-to-end (output tersimpan)
colab/      notebook untuk Google Colab
data/eval/  set dev dan set uji
reports/    hasil evaluasi
lembar_kerja/  lembar untuk menulis pertanyaan set uji
```
"""
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "EVALUASI.md").write_text(teks, encoding="utf-8")


# ====================================================================================== MODEL CARD
def buat_model_card(d):
    fin, amb, ch = d["fin"], d["amb"], d["ch"]
    k, pa = kolom_eval(fin)
    n_ch, n_idx, n_doc = len(ch), int(ch["layak_indeks"].sum()), ch["dokumen"].nunique()
    per_jenis = (ch[ch["layak_indeks"]].drop_duplicates("chunk_id").groupby("jenis").agg(dokumen=("dokumen", "nunique"), chunk=("chunk_id", "size"))
                 .sort_values("chunk", ascending=False).head(8))
    teks = f"""# Kartu Sistem: Asisten Regulasi Kepemiluan

## 1. Tujuan dan penggunaan

Membantu orang menemukan Pasal peraturan kepemiluan yang sesuai dengan pertanyaannya, lengkap dengan sumbernya
(peraturan, Pasal, halaman, baris). Contohnya dipakai mahasiswa, pegiat pemilu, atau penyelenggara.

Bukan untuk:

1. Memberi nasihat atau tafsir hukum. Naskah resmi dan status berlakunya tetap harus dicek.
2. Menentukan peraturan mana yang berlaku saat dua peraturan berbeda. Dataset tidak memuat status berlaku atau dicabut.
3. Menjawab hal di luar peraturan kepemiluan yang ada di dataset, misalnya pajak atau hasil pemilu.
4. Menjadi satu-satunya sumber dalam sengketa pemilu atau dokumen resmi.

## 2. Data

- Sumber: *Indonesian legislation as data* (Mendeley Data, CC BY 4.0), {n_doc} peraturan 1945 sampai 2024, teks hasil ekstraksi PDF resmi dari portal JDIH.
- Setelah diolah: {n_ch} chunk ({n_idx} diindeks), per Pasal, ayat, atau butir definisi.
- Komposisi (diindeks):

{md(per_jenis)}

- Sebagian besar aturan KPU dan Bawaslu. Undang-undang dan peraturan pemerintah sedikit.
  Peraturan yang tidak ada di dataset tidak bisa dijawab.
- Teksnya hasil ekstraksi PDF, jadi masih ada kata terpotong dan sisa header. Dua undang-undang tidak punya penanda Pasal.

## 3. Komponen dan performa

| Komponen | Model atau metode |
|---|---|
| Embedding | `intfloat/multilingual-e5-base` (dihitung sekali, disimpan) |
| Rerank | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` pada 30 kandidat |
| Ambang fallback | {amb["ambang"]} pada skor reranker, dipilih di set dev (Youden) |
| Jawaban | kutipan langsung Pasal teratas, plus ketentuan terkait dan peringatan sumber lebih baru |
| Mode LLM (opsional) | `{d["api"]["model_llm"]}` meringkas tiga Pasal teratas, lalu hasilnya dicek |

Hasil di set dev ({fin["n_dapat_dijawab"]} pertanyaan yang bisa dijawab, {fin["n_di_luar_topik"]} di luar topik):

{md(pd.DataFrame({"Set dev": k}).round(3))}

Menurut jenis pertanyaan di set dev:

{md(tabel_jenis(pa))}

Hasil di set uji:

{bagian_uji(d)}

Latency diukur di MacBook Pro (RAM 64 GB), tanpa GPU.

## 4. Keterbatasan

- Aturan lama dan baru tampil berdampingan karena dataset tidak punya status berlaku. Tahun tiap sumber ditampilkan dan ada peringatan kalau ada sumber yang lebih baru, tapi sistem tidak menentukan mana yang berlaku.
- Pertanyaan di luar topik bisa saja lolos kalau topiknya kebetulan mirip. Di set dev {pct(k["Di luar topik ditolak benar"])} ditolak, tapi jumlahnya cuma {fin["n_di_luar_topik"]}.
- Pertanyaan sah kadang ditolak, terutama yang pendek dan berbahasa sehari-hari ({pct(k["Pertanyaan sah ditolak keliru"], 1)} di set dev, lebih tinggi di set uji).
- Kadang topiknya benar tapi lembaga atau tingkatnya salah (misalnya KPU atau Bawaslu, kecamatan atau kabupaten). Belum ada filter lembaga.
- Banyak Pasal isinya sama di beberapa peraturan, jadi sumber lain ikut ditampilkan sebagai ketentuan terkait.
- Ringkasan LLM bisa mengubah makna, karena yang dicek hanya nomor Pasal dan angka. Sumber asli selalu ditampilkan, dan kutipan langsung tetap tersedia.
- Di mode LLM, pertanyaan dikirim ke penyedia model. Hal ini diberitahukan di halaman web dan bisa dimatikan.
- Log menyimpan teks pertanyaan. Untuk pemakaian sungguhan perlu persetujuan pengguna dan batas penyimpanan.

## 5. Pemantauan

Lihat bagian Pemantauan di [EVALUASI.md](EVALUASI.md). Alarm menyala kalau error, latency, fallback, atau umpan balik negatif naik, atau keyakinan median turun.
Fallback yang tinggi berarti datanya kurang atau pertanyaan pengguna berubah.

## 6. Rencana

1. Coba reranker yang lebih kuat (BGE reranker v2 m3).
2. Tambah data status berlaku dan tanggal pencabutan.
3. Filter berdasarkan lembaga dan wilayah yang disebut dalam pertanyaan.
4. Perbanyak set evaluasi, dan minta orang yang paham hukum meninjaunya.
5. Sebelum dipakai sungguhan: tinjauan ahli hukum dan kebijakan privasi untuk log.
"""
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "MODEL_CARD.md").write_text(teks, encoding="utf-8")


# ====================================================================================== ANALISIS KESALAHAN
CATATAN_PASAL = {
    "dev-002": ("Pasal kembar", "Pasal 32 (tim seleksi KPU) isinya sama dengan Pasal 129 acuan (tim seleksi lain di undang-undang yang sama) kecuali nomor rujukan. Jawabannya tetap benar."),
    "dev-009": ("Jawaban lain yang benar", "Dua peraturan pemerintah lama mengatur hal yang sama dengan kata berbeda (rapat khusus Panitia Pemungutan Suara)."),
    "dev-014": ("Kesalahan sistem", "Pasal terkait yang ditemukan membahas tanggung jawab administrasi, bukan 'kepada siapa' sekretariat bertanggung jawab."),
    "dev-031": ("Peraturan lebih baru", "PKPU 8/2022 menyebut 6 bulan, acuan (PKPU 3/2015) menyebut 7 bulan. Jawaban sistem memakai aturan yang lebih baru. Tahun peraturan harus terlihat."),
    "dev-036": ("Kesalahan sistem", "Topiknya sama tetapi pelakunya berbeda: yang ditemukan peran Bawaslu, yang ditanyakan peran KPU."),
    "dev-043": ("Kesalahan sistem", "Tingkat salah: sekretariat Panwaslu kecamatan, bukan kabupaten atau kota."),
    "dev-a07": ("Kesalahan sistem (salah subjek)", "Yang ditemukan syarat anggota PPK, PPS, dan KPPS (UU 7/2017 Pasal 72), bukan syarat anggota KPU (Pasal 21)."),
}


def buat_analisis(d):
    det, dev, ch = d["det"], d["dev"].set_index("id"), d["ch"].set_index("chunk_id")
    j = det[det["dapat_dijawab"]]
    gagal = j[~j["sitasi_benar"]]
    baris = []
    n_tolak_benar = n_tolak_salah = 0
    for r in gagal.itertuples():
        top = ch.loc[r.sumber_teratas] if r.sumber_teratas in ch.index else None
        pola = list(dev.loc[r.id].get("fakta", []) or [])
        top_benar = bool(pola and top is not None and all(re.search(x, top["teks"], re.I) for x in pola))
        if r.fallback and r.asal == "awam" and top_benar:
            jenis, ket = "Ditolak keliru (sumber teratas benar)", f"Skor keyakinan {r.keyakinan} di bawah ambang, padahal sumber teratas ({top['pasal']}) memuat faktanya."
            n_tolak_benar += 1
        elif r.fallback:
            jenis, ket = "Tidak ditemukan (sumber teratas tidak relevan)", f"Skor keyakinan {r.keyakinan}. Sumber teratas ({top['pasal'] if top is not None else '-'}) tidak memuat faktanya, jadi menolak di sini wajar; masalahnya di retrieval."
            n_tolak_salah += 1
        elif r.id in CATATAN_PASAL:
            jenis, ket = CATATAN_PASAL[r.id]
        elif r.asal == "awam" and r.fakta_top3 is True:
            jenis, ket = "Jawaban lain yang benar", "Fakta yang dicari muncul di tiga sumber teratas, tetapi dari peraturan lain, bukan Pasal acuan."
        else:
            jenis, ket = "Perlu ditinjau", "Belum dianalisis manual."
        baris.append({"Soal": r.id, "Jenis": r.asal, "Pertanyaan": r.pertanyaan, "Hasil": jenis, "Catatan": ket,
                      "Sumber teratas": f"{top['pasal'] if top is not None else '-'} ({str(top['judul'])[:40] if top is not None else '-'})"})
    t = pd.DataFrame(baris)
    n_total = len(j)
    teks = f"""# Analisis kesalahan pada set dev

Dari {n_total} pertanyaan yang bisa dijawab, {len(gagal)} tidak memuat Pasal acuan di tiga sumber teratas, atau ditolak.
Kolom "Hasil" dan "Catatan" disusun dengan bantuan LLM dan belum dicek ulang manual, jadi angka resminya tetap yang di README.
Untuk pertanyaan awam, benar tidaknya sumber teratas ditentukan otomatis dari ada atau tidaknya faktanya di teks.

{md(t, index=False)}

## Pola yang terlihat

1. Kegagalan paling banyak di pertanyaan awam. Dari daftar di atas, {n_tolak_benar} pertanyaan ditolak padahal sumber teratasnya sudah benar
   (skor reranker rendah untuk kalimat pendek dan kosakata sehari-hari), dan {n_tolak_salah} ditolak karena sumber teratasnya memang tidak relevan (masalah retrieval, menolak di sini wajar).
   Kalibrasi ambang tidak bisa menyelamatkan kelompok pertama tanpa membuat lebih banyak pertanyaan di luar topik lolos.
2. Banyak Pasal hampir sama antar peraturan dan antar tahun, sehingga pertanyaan tanpa tahun atau tingkat lembaga punya lebih dari satu jawaban sah.
3. Kesalahan sistem umumnya salah lembaga (KPU, Bawaslu, PPK/PPS/KPPS) atau salah tingkat (kecamatan atau kabupaten).

## Ide perbaikan

- Reranker lebih kuat (BGE reranker v2 m3; unduhan modelnya terputus sehingga belum dievaluasi).
- Filter lunak dari lembaga dan tingkat wilayah yang disebut dalam pertanyaan.
- Skor keyakinan yang tidak hanya dari reranker (misalnya dengan kesepakatan antar retriever), diuji di set uji.
- Tampilkan tahun peraturan di setiap sumber (sudah ada) dan tambahkan status berlaku di data.
"""
    (ROOT / "docs" / "analisis_kesalahan_dev.md").write_text(teks, encoding="utf-8")


def main():
    d = muat()
    buat_readme(d)
    buat_evaluasi(d)
    buat_model_card(d)
    buat_analisis(d)
    print("ditulis: README.md, docs/EVALUASI.md, docs/MODEL_CARD.md, docs/analisis_kesalahan_dev.md")


if __name__ == "__main__":
    main()
