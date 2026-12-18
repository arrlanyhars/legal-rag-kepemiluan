# Evaluasi

Hit@k artinya Pasal acuan muncul di k hasil teratas. Akurasi sitasi artinya sistem menjawab dan Pasal acuan ada di sumber yang dikutip.

## Set dev

69 pertanyaan yang jawabannya ada di data dan 20 di luar topik. Set ini ikut dipakai untuk memilih metode dan ambang.

|                                      |   Set dev (gabungan) |
|:-------------------------------------|---------------------:|
| Hit@1                                |                0.71  |
| Hit@3                                |                0.855 |
| Akurasi sitasi                       |                0.841 |
| Akurasi sitasi (dengan Pasal kembar) |                0.855 |
| Recall kata kunci jawaban            |                0.889 |
| Di luar topik ditolak benar          |                1     |
| Pertanyaan sah ditolak keliru        |                0.058 |
| Latency median (ms)                  |              177.4   |
| Latency p95 (ms)                     |              225.8   |

Menurut jenis pertanyaan:

|                                      |   Jumlah |   Hit@1 |   Hit@3 |   Akurasi sitasi |   Sitasi (Pasal kembar) |   Ditolak keliru | Fakta ada di top-3   |
|:-------------------------------------|---------:|--------:|--------:|-----------------:|------------------------:|-----------------:|:---------------------|
| Ditulis dari teks Pasal              |       56 |   0.75  |   0.911 |            0.911 |                   0.929 |            0     | -                    |
| Gaya awam (pendek, kata sehari-hari) |       13 |   0.538 |   0.615 |            0.538 |                   0.538 |            0.308 | 0.615                |

## Set uji

|                                      |   Set uji |
|:-------------------------------------|----------:|
| Hit@1                                |     0.4   |
| Hit@3                                |     0.6   |
| Akurasi sitasi                       |     0.475 |
| Akurasi sitasi (dengan Pasal kembar) |     0.475 |
| Recall kata kunci jawaban            |     0.77  |
| Di luar topik ditolak benar          |     1     |
| Pertanyaan sah ditolak keliru        |     0.35  |
| Latency median (ms)                  |   193.1   |
| Latency p95 (ms)                     |   238.6   |

Jumlah: 40 pertanyaan yang bisa dijawab dan 8 di luar topik. Set ini tidak dipakai untuk menyetel apa pun. Angkanya lebih rendah dari set dev: set dev ikut dipakai menyetel, dan banyak pertanyaan di set uji memakai bahasa sehari-hari, yang memang kelemahan sistem ini.

## Perbandingan metode

| Metode                                |   Hit@1 |   Hit@3 |   Hit@5 |   Hit@10 |   MRR |
|:--------------------------------------|--------:|--------:|--------:|---------:|------:|
| BM25 saja                             |   0.522 |   0.609 |   0.681 |    0.768 | 0.589 |
| Embedding MiniLM (model Task 07)      |   0.188 |   0.29  |   0.362 |    0.435 | 0.273 |
| Hybrid MiniLM + BM25                  |   0.261 |   0.464 |   0.594 |    0.71  | 0.413 |
| Embedding e5-base saja                |   0.594 |   0.725 |   0.768 |    0.855 | 0.68  |
| Hybrid e5-base + BM25                 |   0.507 |   0.725 |   0.797 |    0.841 | 0.632 |
| e5-base lalu rerank (mmarco)          |   0.71  |   0.855 |   0.913 |    0.942 | 0.791 |
| Hybrid e5 + BM25 lalu rerank (mmarco) |   0.696 |   0.826 |   0.884 |    0.913 | 0.771 |

- MiniLM dari Task 07 jauh tertinggal. Model itu hanya membaca sekitar 128 token per chunk dan kurang cocok untuk bahasa hukum.
- Kenaikan terbesar datang dari rerank, terutama di Hit@1 dan Hit@3.
- Menambah BM25 (hybrid) tidak membantu setelah rerank. Perbandingan dengan ambang masing-masing:

|                               |   dense + rerank (final) |   hybrid + rerank |
|:------------------------------|-------------------------:|------------------:|
| Hit@1                         |                    0.71  |             0.696 |
| Hit@3                         |                    0.855 |             0.826 |
| Akurasi sitasi                |                    0.841 |             0.812 |
| Sah ditolak keliru            |                    0.058 |             0.072 |
| Latency retrieval median (ms) |                   18.2   |            46.3   |

  Selisihnya cuma satu atau dua pertanyaan, jadi kami pilih yang lebih sederhana, yaitu dense + rerank.
- Kami sempat mencoba meringkas dengan model lokal Qwen2.5-1.5B. Dari 56 jawaban, 82% tidak lolos pemeriksaan (angka atau Pasal
  tidak ada di sumber, atau model bilang tidak tahu) dan waktunya jadi beberapa detik, jadi tidak kami pakai. Percobaan ini memakai 56 pertanyaan
  dev awal dengan konfigurasi hybrid.
- Ambang 3.3758 dipilih dengan indeks Youden pada skor rerank (AUC 0.9949): 94.2% pertanyaan sah dijawab dan
  100% pertanyaan di luar topik ditolak di set dev. Kalau ambangnya diturunkan supaya pertanyaan awam lolos, pertanyaan di luar topik ikut lolos.

## Mode LLM

|                     |   Kutipan langsung |   LLM (gpt-6-luna) |
|:--------------------|-------------------:|-------------------:|
| Hit@3               |              0.855 |              0.855 |
| Akurasi sitasi      |              0.841 |              0.841 |
| Sah ditolak keliru  |              0.058 |              0.058 |
| Latency median (ms) |            177.4   |           1808.3   |

Cara mencari Pasalnya sama, jadi tiga angka pertama tidak berubah. Dari 65 jawaban, 3 diganti kutipan langsung:
3 tidak lolos pemeriksaan dan 0 karena API gagal.

Kami juga sempat mencoba Gemini (gemini-3.5-flash-lite) di set dev yang sama: Hit@3 dan akurasi sitasi sama, 5 dari 65 jawaban diganti kutipan langsung.

Pemeriksaan hanya mencocokkan nomor Pasal dan angka, tidak memeriksa makna. Waktu uji coba awal, model pernah menulis kampanye berlangsung
"selama 25 hari" padahal di peraturan tertulis "sejak 25 hari setelah penetapan daftar calon tetap", dan itu lolos. Prompt sudah kami perbaiki
untuk kasus tersebut, tapi ketepatan isi jawaban belum dievaluasi menyeluruh. Sumber asli tetap ditampilkan di bawah jawaban.

## Pemantauan

Setiap permintaan ke API dicatat di `logs/permintaan.jsonl` (waktu, id, panjang pertanyaan, fallback, keyakinan, latency, sumber teratas, umpan balik).
`python scripts/laporan_monitoring.py` meringkas log dan memberi alarm kalau error rate lebih dari 1%, p95 latency lebih dari 2000 ms, fallback rate lebih dari 35%,
lebih dari 30% umpan balik "tidak membantu", atau keyakinan median turun lebih dari 25% dari set dev.

Simulasi dua minggu (`scripts/simulasi_trafik.py`, trafik buatan, bukan pengguna sungguhan): minggu 1 normal (93 permintaan, fallback 9%,
p95 188.7 ms, tanpa alarm). Di minggu 2 pertanyaan bergeser ke hal yang tidak ada di data (72 permintaan): fallback naik ke 72%
dan keyakinan median turun ke 5.454, sehingga 2 alarm menyala.

## Isi folder

```
src/        kode sistem: chunking, retrieval, alur RAG, tag topik, generator LLM, API
web/        halaman web
scripts/    evaluasi, kalibrasi ambang, pemantauan, simulasi, pembuat dokumen
tests/      6 berkas tes
notebooks/  demo end-to-end (output tersimpan)
colab/      notebook untuk Google Colab
data/eval/  set dev dan set uji
reports/    hasil evaluasi
lembar_kerja/  lembar untuk menulis pertanyaan set uji
```
