# Asisten Regulasi Kepemiluan (Legal RAG)

Tanya jawab seputar peraturan kepemiluan Indonesia. Pertanyaan dicocokkan ke Pasal di 378 peraturan (1945 sampai 2024),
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
  -> embedding multilingual-e5-base: 30 kandidat Pasal dari 20647 chunk
  -> rerank cross-encoder -> skor
  -> skor di bawah 3.3758: tidak dijawab
  -> selain itu: tampilkan Pasal teratas (atau ringkasannya), sumbernya, dan peringatan kalau ada peraturan lebih baru
```

Teks peraturan digabung lagi per Pasal (20887 chunk). Pasal yang panjang dipecah di batas ayat, dan Pasal 1 dipecah per butir definisi (4759 butir).
Ambang 3.3758 dipilih dari skor rerank di set dev (indeks Youden). Perbandingan metode dan hasil lengkapnya ada di [docs/EVALUASI.md](docs/EVALUASI.md).

## Data

Al Qausar, M. J., Prabowo, H., Arifin, Y., & Isa, S. *Indonesian legislation as data: 90,588 norm units extracted from 378 official
regulatory PDFs (1945-2024) with resolvable provenance records.* Mendeley Data, V1, 2026. DOI 10.17632/8wpjvhh7g2.1. Lisensi CC BY 4.0.
Datanya diunduh otomatis oleh `scripts/siapkan_data.py`.

## Hasil

|                               |   Set dev |   Set uji |
|:------------------------------|----------:|----------:|
| Hit@1                         |     0.71  |     0.4   |
| Hit@3                         |     0.855 |     0.6   |
| Akurasi sitasi                |     0.841 |     0.475 |
| Di luar topik ditolak benar   |     1     |     1     |
| Pertanyaan sah ditolak keliru |     0.058 |     0.35  |
| Latency median (ms)           |   177.4   |   193.1   |

Set uji (40 pertanyaan yang bisa dijawab dan 8 di luar topik) tidak dipakai untuk menyetel, jadi angkanya lebih rendah dan lebih mendekati kenyataan. Set dev ikut dipakai untuk memilih metode dan ambang. Hasilnya bagus kalau pertanyaan memakai istilah yang mirip peraturan. Untuk pertanyaan pendek dengan bahasa sehari-hari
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
- Cakupannya 378 peraturan, kebanyakan aturan KPU dan Bawaslu. Peraturan terbaru bisa belum ada.
- Pemeriksaan jawaban LLM hanya mencocokkan nomor Pasal dan angka, tidak memeriksa makna.
- Set dev kecil (89 pertanyaan) dan pertanyaan serta jawaban acuannya dibuat dengan LLM dan belum diperiksa manual.
