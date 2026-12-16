# Kartu Sistem: Asisten Regulasi Kepemiluan

## 1. Tujuan dan penggunaan

Membantu orang menemukan Pasal peraturan kepemiluan yang sesuai dengan pertanyaannya, lengkap dengan sumbernya
(peraturan, Pasal, halaman, baris). Contohnya dipakai mahasiswa, pegiat pemilu, atau penyelenggara.

Bukan untuk:

1. Memberi nasihat atau tafsir hukum. Naskah resmi dan status berlakunya tetap harus dicek.
2. Menentukan peraturan mana yang berlaku saat dua peraturan berbeda. Dataset tidak memuat status berlaku atau dicabut.
3. Menjawab hal di luar peraturan kepemiluan yang ada di dataset, misalnya pajak atau hasil pemilu.
4. Menjadi satu-satunya sumber dalam sengketa pemilu atau dokumen resmi.

## 2. Data

- Sumber: *Indonesian legislation as data* (Mendeley Data, CC BY 4.0), 378 peraturan 1945 sampai 2024, teks hasil ekstraksi PDF resmi dari portal JDIH.
- Setelah diolah: 20887 chunk (20647 diindeks), per Pasal, ayat, atau butir definisi.
- Komposisi (diindeks):

| jenis                |   dokumen |   chunk |
|:---------------------|----------:|--------:|
| Peraturan KPU        |       190 |   10208 |
| Peraturan Bawaslu    |       120 |    6691 |
| Undang-Undang        |         6 |     918 |
| Peraturan Pemerintah |         9 |     858 |
| Peraturan DKPP       |        15 |     517 |
| Peraturan Kapolri    |         7 |     437 |
| Peraturan Menteri    |         3 |     254 |
| Perppu               |         5 |     151 |

- Sebagian besar aturan KPU dan Bawaslu. Undang-undang dan peraturan pemerintah sedikit.
  Peraturan yang tidak ada di dataset tidak bisa dijawab.
- Teksnya hasil ekstraksi PDF, jadi masih ada kata terpotong dan sisa header. Dua undang-undang tidak punya penanda Pasal.

## 3. Komponen dan performa

| Komponen | Model atau metode |
|---|---|
| Embedding | `intfloat/multilingual-e5-base` (dihitung sekali, disimpan) |
| Rerank | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` pada 30 kandidat |
| Ambang fallback | 3.3758 pada skor reranker, dipilih di set dev (Youden) |
| Jawaban | kutipan langsung Pasal teratas, plus ketentuan terkait dan peringatan sumber lebih baru |
| Mode LLM (opsional) | `gemini-3.5-flash-lite` meringkas tiga Pasal teratas, lalu hasilnya dicek |

Hasil di set dev (69 pertanyaan yang bisa dijawab, 20 di luar topik):

|                                      |   Set dev |
|:-------------------------------------|----------:|
| Hit@1                                |     0.71  |
| Hit@3                                |     0.855 |
| Akurasi sitasi                       |     0.841 |
| Akurasi sitasi (dengan Pasal kembar) |     0.855 |
| Recall kata kunci jawaban            |     0.889 |
| Di luar topik ditolak benar          |     1     |
| Pertanyaan sah ditolak keliru        |     0.058 |
| Latency median (ms)                  |   177.4   |
| Latency p95 (ms)                     |   225.8   |

Menurut jenis pertanyaan di set dev:

|                                      |   Jumlah |   Hit@1 |   Hit@3 |   Akurasi sitasi |   Sitasi (Pasal kembar) |   Ditolak keliru | Fakta ada di top-3   |
|:-------------------------------------|---------:|--------:|--------:|-----------------:|------------------------:|-----------------:|:---------------------|
| Ditulis dari teks Pasal              |       56 |   0.75  |   0.911 |            0.911 |                   0.929 |            0     | -                    |
| Gaya awam (pendek, kata sehari-hari) |       13 |   0.538 |   0.615 |            0.538 |                   0.538 |            0.308 | 0.615                |

Hasil di set uji:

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

Latency diukur di MacBook Pro (RAM 64 GB), tanpa GPU.

## 4. Keterbatasan

- Aturan lama dan baru tampil berdampingan karena dataset tidak punya status berlaku. Tahun tiap sumber ditampilkan dan ada peringatan kalau ada sumber yang lebih baru, tapi sistem tidak menentukan mana yang berlaku.
- Pertanyaan di luar topik bisa saja lolos kalau topiknya kebetulan mirip. Di set dev 100% ditolak, tapi jumlahnya cuma 20.
- Pertanyaan sah kadang ditolak, terutama yang pendek dan berbahasa sehari-hari (5.8% di set dev, lebih tinggi di set uji).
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
