#!/usr/bin/env python3
"""Tulis notebooks/01_demo_end_to_end.ipynb (dijalankan terpisah dengan nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda t: nbf.v4.new_markdown_cell(t)
code = lambda t: nbf.v4.new_code_cell(t)
nb.cells = [
    md("# Demo end-to-end: Asisten Regulasi Kepemiluan\n\nNotebook ini menjalankan alur lengkap pada satu mesin: muat chunk, retrieval, rerank, jawaban bersitasi, dan fallback. Bisa dijalankan di laptop maupun Google Colab."),
    md("## 0. Persiapan\n\nDi Colab: unggah folder proyek (atau clone repo), lalu jalankan sel di bawah. Embedding sudah tersimpan di `data/processed/` sehingga tidak dihitung ulang kalau berkasnya ikut diunggah (kalau harus dihitung, sekitar 5 menit di MacBook Pro RAM 64 GB)."),
    code("""import os, sys, subprocess
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("root:", ROOT.name)"""),
    md("## 1. Data: chunk per Pasal"),
    code("""import pandas as pd
from src.chunking import bangun_chunk
if not (ROOT / "data/processed/chunks.jsonl").exists():
    bangun_chunk().to_json(ROOT / "data/processed/chunks.jsonl", orient="records", lines=True, force_ascii=False)
ch = pd.read_json(ROOT / "data/processed/chunks.jsonl", lines=True)
print(f"{len(ch)} chunk dari {ch['dokumen'].nunique()} dokumen, {int(ch['layak_indeks'].sum())} layak diindeks")
print(ch['jenis'].value_counts().head(6).to_string())
print()
print(ch[ch['jenis_chunk'] == 'pasal'].sample(2, random_state=3)[['judul', 'pasal', 'n_token']].to_string())"""),
    md("## 2. Membangun sistem\n\nPencarian dengan embedding `multilingual-e5-base`, lalu rerank cross-encoder. Ambang fallback dibaca dari `reports/ambang.json` (dikalibrasi di set dev)."),
    code("""import json
from src.rag import Konfigurasi, RAG
from src.retrieval import Retriever
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
ambang = json.loads((ROOT / "reports/ambang.json").read_text())["ambang"]
rag = RAG(Retriever(), Konfigurasi(reranker=RERANKER, ambang=ambang, top_k=3))
rag.jawab("pemanasan")
print("siap. ambang fallback =", ambang)"""),
    md("## 3. Pertanyaan yang bisa dijawab"),
    code("""def tampil(q):
    h = rag.jawab(q)
    print("Q:", q)
    print("   fallback:", h.fallback, "| keyakinan:", round(h.keyakinan, 2), "| waktu:", round(h.latency_ms["total"]), "ms")
    print("A:", h.jawaban[:600])
    for s in h.sumber:
        print(f"   - {s['pasal']} | {s['judul'][:70]} | hal {s['halaman']} baris {s['baris']} | skor {s['skor']}")
    print()
for q in ["Berapa lama masa kampanye pemilu presiden?",
          "Pemilih yang pindah tempat tinggal harus melapor ke siapa?",
          "Siapa yang menetapkan hakim khusus tindak pidana pemilihan?"]:
    tampil(q)"""),
    md("## 4. Pertanyaan di luar topik harus ditolak"),
    code("""for q in ["Bagaimana cara membuat nasi goreng?", "Bagaimana sistem pemilihan presiden di Amerika Serikat?", "Berapa tarif pajak penghasilan karyawan swasta?"]:
    tampil(q)"""),
    md("## 5. Aturan yang sama di tahun berbeda\n\nPeraturan lama dan baru bisa mengatur hal yang sama dengan angka berbeda. Sistem menampilkan beberapa sumber supaya ini terlihat, tetapi tahun peraturan perlu dicek."),
    code("""tampil("Kapan PPS dibentuk dan kapan dibubarkan?")"""),
    md("## 6. Evaluasi di set dev"),
    code("""print(json.dumps(json.loads((ROOT / "reports/pipeline_dev_ekstraktif.json").read_text()), indent=2, ensure_ascii=False))"""),
]
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
nbf.validator.normalize(nb)
nbf.write(nb, "notebooks/01_demo_end_to_end.ipynb")
print("notebook ditulis")
