#!/usr/bin/env python3
"""Tulis colab/Legal_RAG_Colab.ipynb: SATU notebook mandiri untuk Google Colab.

Semua kode sumber (src/chunking.py, retrieval.py, rag.py) disalin ke dalam notebook lewat %%writefile,
jadi notebook ini tidak butuh berkas lain. Data diunduh dari Mendeley saat dijalankan.
"""
import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
amb = json.loads((ROOT / "reports" / "ambang.json").read_text())["ambang"]

import pandas as pd

P = json.loads((ROOT / "reports" / "pipeline_dev_ekstraktif.json").read_text())
PP = P["per_asal"]
_r = pd.read_csv(ROOT / "reports" / "retrieval_dev.csv", index_col=0)
_rr = pd.read_csv(ROOT / "reports" / "rerank_dev.csv", index_col=0)
_nama = {"bm25": "BM25 saja", "dense paraphrase-multilingual-MiniLM-L12-v2": "Embedding MiniLM (model tugas sebelumnya)",
         "hybrid (rrf) paraphrase-multilingual-MiniLM-L12-v2": "Hybrid BM25 + MiniLM",
         "dense multilingual-e5-base": "Embedding e5-base", "hybrid (rrf) multilingual-e5-base": "Hybrid BM25 + e5-base"}
_baris = [("| Metode | Hit@1 | Hit@3 | Hit@10 | MRR |", "|---|---|---|---|---|")]
_rows = [(_nama.get(i, i), r) for i, r in _r.iterrows()]
_rows += [("e5-base + rerank (final)", _rr.iloc[0])]
TABEL_METODE = "\n".join([_baris[0][0], _baris[0][1]] + [f"| {n} | {r['Hit@1']:.2f} | {r['Hit@3']:.2f} | {r['Hit@10']:.2f} | {r['MRR']:.2f} |" for n, r in _rows])

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell


def tulis(path):
    return code(f"%%writefile {{PROJ}}/{path}\n" + (ROOT / path).read_text(encoding="utf-8"))


nb = nbf.v4.new_notebook()
nb.cells = [
    md("""# Asisten Regulasi Kepemiluan (Legal RAG)

Tanya jawab peraturan kepemiluan Indonesia. Jawabannya kutipan Pasal beserta sumbernya.

Semua kode ada di notebook ini, jadi tidak perlu mengunggah apa pun.

### Cara pakai (3 langkah)
1. Menu Runtime > Change runtime type > T4 GPU (gratis, supaya lebih cepat).
2. Menu Runtime > Run all. Tunggu sekitar 5 sampai 10 menit pertama kali (unduh data dan model, hitung embedding).
3. Scroll ke bagian 5 (Aplikasi tanya jawab), lalu ketik pertanyaanmu di kotak yang muncul.

### Cara kerja singkat

```
pertanyaan
   |  (1) perluas istilah sehari-hari ("pencoblosan" -> "pemungutan suara")
   v
embedding multilingual-e5-base  ->  kandidat Pasal (cepat, kasar)
   |  (2) rerank cross-encoder    ->  urutan akhir (lambat, teliti)
   v
skor teratas >= ambang ?
   |-- ya    -> jawaban = kutipan Pasal + peraturan + halaman + baris
   |-- tidak -> ditolak ("tidak ditemukan"), tidak mengarang
```

| Langkah di notebook | Waktu perkiraan (GPU T4) |
|---|---|
| 1 Pasang paket | 1 menit |
| 2 Tulis kode sumber | detik |
| 3 Unduh data dan potong per Pasal | 1 sampai 2 menit |
| 4 Hitung embedding (sekali) dan muat model | 3 sampai 6 menit |
| 5 sampai 8 Tanya jawab dan hasil | sekitar 1 detik per pertanyaan |

Cakupannya 378 peraturan kepemiluan (mayoritas PKPU dan Perbawaslu). Ini alat bantu pencarian, bukan nasihat hukum."""),
    md("## 1. Pasang paket"),
    code("!pip install -q sentence-transformers rank-bm25 tabulate gradio"),
    md("## 2. Tulis kode sumber\n\nTiga berkas di bawah adalah kode sistemnya (disalin dari proyek). Tidak perlu diubah."),
    code("""import os, sys
from pathlib import Path
BASE = Path("/content") if Path("/content").exists() else Path.cwd() / "colab_run"
PROJ = BASE / "legal_rag"
(PROJ / "src").mkdir(parents=True, exist_ok=True)
(PROJ / "src" / "__init__.py").write_text("")
os.environ["PROJ"] = str(PROJ)
sys.path.insert(0, str(PROJ))
print("folder kerja:", PROJ)"""),
    tulis("src/chunking.py"),
    tulis("src/retrieval.py"),
    tulis("src/rag.py"),
    md("""## 3. Unduh data dan potong per Pasal

Dataset: *Indonesian legislation as data* (Mendeley Data, CC BY 4.0). Penulis: M. J. Al Qausar, H. Prabowo, Y. Arifin, S. Isa (Binus University). DOI 10.17632/8wpjvhh7g2.1."""),
    code("""import io, urllib.request, zipfile
URL = "https://data.mendeley.com/public-api/zip/8wpjvhh7g2/download/1"
if not any((PROJ / "data_raw").glob("Indonesian legislation*/units.csv")):
    print("mengunduh dataset (sekitar 7 MB) ...")
    # Mendeley menolak (403) identitas bawaan Python. Cukup memperkenalkan diri dengan nama proyek.
    req = urllib.request.Request(URL, headers={"User-Agent": "legal-rag-student-project/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(PROJ / "data_raw")

import importlib
import src.chunking as chunking
importlib.reload(chunking)
chunks = chunking.bangun_chunk()
(PROJ / "data" / "processed").mkdir(parents=True, exist_ok=True)
chunks.to_json(PROJ / "data" / "processed" / "chunks.jsonl", orient="records", lines=True, force_ascii=False)
print(f"{len(chunks)} chunk dari {chunks['dokumen'].nunique()} dokumen; {int(chunks['layak_indeks'].sum())} layak diindeks")
print(chunks['jenis'].value_counts().head(5).to_string())"""),
    md("""## Embedding jadi (supaya tidak perlu menunggu lama)

Menghitung embedding tanpa GPU bisa berjam-jam. Sel ini memakai berkas `embedding_e5_float16.npy` yang sudah dihitung: diunduh otomatis kalau `EMB_ID` terisi, atau diambil dari berkas yang kamu unggah ke panel *Files* Colab. Kalau keduanya tidak ada, embedding dihitung sendiri di langkah 4."""),
    code("""import numpy as np
EMB_ID = "11FGmhVmIAPA10s_w_7XPDVj4UFe-Bh7H"   # id berkas di Google Drive (akses: siapa saja yang punya link)
sumber = BASE / "embedding_e5_float16.npy"
tujuan = PROJ / "data" / "processed" / "emb_intfloat_multilingual_e5_base.npy"
if not tujuan.exists():
    if not sumber.exists() and EMB_ID:
        urllib.request.urlretrieve(f"https://drive.google.com/uc?export=download&id={EMB_ID}", sumber)
    if sumber.exists():
        v = np.load(sumber)
        assert len(v) == int(chunks["layak_indeks"].sum()), "embedding tidak cocok dengan data"
        np.save(tujuan, v.astype(np.float32))
print("embedding jadi dipakai" if tujuan.exists() else "embedding akan dihitung di langkah 4 (lama tanpa GPU)")"""),
    md("## 4. Bangun sistem (embedding dihitung sekali)\n\nPertama kali butuh beberapa menit karena model diunduh dan semua chunk diubah jadi vektor."),
    code(f"""import json
from src.rag import Konfigurasi, RAG
from src.retrieval import Retriever

RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
AMBANG = {amb}     # dikalibrasi di set dev proyek; di bawah ini pertanyaan ditolak (fallback)
retriever = Retriever()
rag = RAG(retriever, Konfigurasi(reranker=RERANKER, ambang=AMBANG, top_k=3))
rag.jawab("pemanasan")
print("siap. ambang fallback =", AMBANG)"""),
    md("""## 5. Aplikasi tanya jawab

Fungsi bantu dulu (jalankan sel ini), lalu sel berikutnya membuka aplikasinya langsung di bawah sel. Di Colab, aplikasi juga mendapat link publik sementara (`...gradio.live`) yang bisa dibuka teman selama sesi masih hidup."""),
    code("""import pandas as pd
from src.rag import perluas_istilah
from src.chunking import judul_pendek

def tanya(q, tampil_teks=700):
    \"\"\"Versi teks: cetak jawaban dan sumber.\"\"\"
    h = rag.jawab(q)
    status = "DITOLAK (di luar cakupan atau tidak yakin)" if h.fallback else "DIJAWAB"
    print(f"Q: {q}")
    print(f"   {status} | keyakinan {h.keyakinan:.2f} | {h.latency_ms['total']:.0f} ms")
    print("A:", h.jawaban[:tampil_teks])
    if not h.fallback:
        for s in h.sumber:
            print(f"   - {s['pasal']} | {s['judul'][:75]} | halaman {s['halaman']}, baris {s['baris']}")
    print()

def ui_tanya(q):
    \"\"\"Dipakai aplikasi: kembalikan (status, jawaban, tabel sumber).\"\"\"
    if not q or not q.strip():
        return "Tulis pertanyaan dulu.", "", pd.DataFrame()
    h = rag.jawab(q)
    if h.fallback:
        status = (f"**Ditolak.** Keyakinan {h.keyakinan:.2f} di bawah ambang {AMBANG}: pertanyaan di luar cakupan atau terlalu "
                  f"umum. Tabel di bawah menunjukkan kandidat terdekat, yang sengaja *tidak* dipakai untuk menjawab.")
    else:
        status = f"**Dijawab.** Keyakinan {h.keyakinan:.2f} (ambang {AMBANG}), {h.latency_ms['total']:.0f} ms."
    tabel = pd.DataFrame([{"Pasal": str(s["pasal"]), "Peraturan": judul_pendek(s["judul"], 70), "Tahun": s["tahun"],
                           "Halaman": s["halaman"], "Baris": s["baris"], "Skor rerank": s["skor"]} for s in h.sumber])
    return status, h.jawaban, tabel

print(ui_tanya("Pemilu diadakan berapa tahun sekali?")[0])"""),
    code("""import gradio as gr

CONTOH = ["Siapa yang menetapkan hakim khusus tindak pidana pemilihan?",
          "Pemilu diadakan berapa tahun sekali?",
          "Apa itu Gakkumdu?",
          "Kapan PPS dibentuk dan dibubarkan?",
          "Bagaimana cara membuat nasi goreng?"]

with gr.Blocks(title="Asisten Regulasi Kepemiluan") as app:
    gr.Markdown("## Asisten Regulasi Kepemiluan\\nJawaban berupa kutipan Pasal asli beserta sumbernya. Alat bantu pencarian, bukan nasihat hukum.")
    kotak = gr.Textbox(label="Pertanyaan", lines=2, placeholder="Contoh: Siapa yang menetapkan hakim khusus tindak pidana pemilihan?")
    tombol = gr.Button("Tanya", variant="primary")
    status = gr.Markdown()
    jawaban = gr.Textbox(label="Jawaban (kutipan Pasal)", lines=10, interactive=False)
    sumber = gr.Dataframe(label="Sumber", interactive=False, wrap=True)
    gr.Examples(examples=[[c] for c in CONTOH], inputs=kotak)
    tombol.click(ui_tanya, kotak, [status, jawaban, sumber])
    kotak.submit(ui_tanya, kotak, [status, jawaban, sumber])

app.launch(debug=False)"""),
    md("""## 6. Lihat cara kerjanya langkah demi langkah

Sel ini menampilkan hasil tiap tahap untuk satu pertanyaan: pencarian embedding, urutan setelah rerank, lalu keputusan ambang."""),
    code("""def bedah(q, n=5):
    q2 = perluas_istilah(q)
    print("Pertanyaan:", q)
    if q2 != q:
        print("Setelah perluasan istilah:", q2)
    def baris(i, s):
        c = rag.r.chunks.iloc[i]
        pasal = c['pasal'] if isinstance(c['pasal'], str) else '(tanpa Pasal)'
        return f"{s:7.3f}  {pasal:<14} {judul_pendek(c['judul'], 70)}"
    kand = rag.r.cari_dense(q2, rag.cfg.dense_model, rag.cfg.n_kandidat)
    print(f"\\nTAHAP 1: pencarian embedding (skor kemiripan), {n} teratas dari {len(kand)} kandidat")
    for i, s in kand[:n]:
        print("  ", baris(i, s))
    urut = rag.r.rerank(q2, [i for i, _ in kand], RERANKER)
    print(f"\\nTAHAP 2: setelah rerank cross-encoder (skor relevansi), {n} teratas")
    for i, s in urut[:n]:
        print("  ", baris(i, s))
    top = urut[0][1]
    keputusan = "DIJAWAB" if top >= AMBANG else "DITOLAK (fallback)"
    print(f"\\nTAHAP 3: skor teratas {top:.2f} {'>=' if top >= AMBANG else '<'} ambang {AMBANG}  ->  {keputusan}")

bedah("Apa itu Gakkumdu?")
print("-" * 80)
bedah("Bagaimana cara membuat nasi goreng?")"""),
    md("""## 7. Uji banyak pertanyaan sekaligus

Tulis satu pertanyaan per baris. Contoh di bawah ada yang berhasil dan ada yang gagal."""),
    code("""daftar = \"\"\"Berapa usia minimal untuk memilih?
Siapa yang menentukan tanggal pencoblosan?
Apa saja tugas KPPS?
Apa itu masa tenang?\"\"\"
for q in [x.strip() for x in daftar.splitlines() if x.strip()]:
    tanya(q, 300)"""),
    md("""## 8. Catatan hasil evaluasi (diukur sebelumnya, bukan dihitung di sini)

Angka di bawah diukur sebelumnya di laptop (Mac), tidak dihitung ulang di Colab.

Diukur dengan 89 pertanyaan yang sudah ada kunci jawabannya. 69 jawabannya ada di data dan 20 di luar topik. Pertanyaan "awam" memakai bahasa sehari-hari, tanpa istilah peraturan. Pertanyaannya dibuat dengan LLM dan belum diperiksa manual, serta dipakai juga untuk memilih metode dan ambang, jadi angkanya cenderung lebih bagus daripada di pertanyaan baru.

Perbandingan metode pencarian (Hit@k = persentase pertanyaan yang Pasal benarnya muncul di k teratas):

""" + TABEL_METODE + """

Sistem final (embedding e5 + rerank + ambang fallback):

| Ukuran | Nilai |
|---|---|
| Hit@1 / Hit@3 | """ + F"{P['Hit@1']:.2f} / {P['Hit@3']:.2f}" + """ |
| Akurasi sitasi (Pasal yang dikutip benar) | """ + F"{P['akurasi_sitasi']:.2f}" + """ |
| Pertanyaan di luar topik yang ditolak benar | """ + F"{P['fallback_benar_di_luar_topik']:.0%}" + """ |
| Pertanyaan sah yang keliru ditolak | """ + F"{P['fallback_keliru_pada_yang_dapat_dijawab']:.1%}" + """ |
| Waktu per pertanyaan (median, MacBook Pro RAM 64 GB) | """ + F"{P['latency_ms']['total']['p50']:.0f} ms" + """ |

Pertanyaan yang memakai bahasa peraturan jauh lebih baik (akurasi sitasi """ + F"{PP['pasal']['akurasi_sitasi']:.2f}" + """) dibanding pertanyaan awam (""" + F"{PP['awam']['akurasi_sitasi']:.2f}" + """, dan """ + F"{PP['awam']['fallback_keliru']:.0%}" + """ di antaranya keliru ditolak). Kenaikan terbesar dari rerank. BM25 (hybrid) tidak membantu setelah rerank."""),
    md("""## Catatan penting

- Pertanyaan pendek dengan bahasa sehari-hari kadang ditolak walau jawabannya ada.
- Aturan bisa berbeda antar tahun. Perhatikan tahun peraturan di sumber, dan baca kotak "Perhatian" pada jawaban kalau muncul.
- Cakupannya 378 peraturan, mayoritas aturan KPU dan Bawaslu. Bukan seluruh hukum Indonesia.
- Hasil adalah kutipan teks peraturan, bukan nasihat hukum.

Detail evaluasi ada di docs/EVALUASI.md di repo."""),
]
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nb.metadata["accelerator"] = "GPU"
nbf.validator.normalize(nb)
out = ROOT / "colab" / "Legal_RAG_Colab.ipynb"
nbf.write(nb, out)
print("ditulis:", out, f"({out.stat().st_size // 1024} KB)")
