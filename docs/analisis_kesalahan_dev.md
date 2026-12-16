# Analisis kesalahan pada set dev

Dari 69 pertanyaan yang bisa dijawab, 11 tidak memuat Pasal acuan di tiga sumber teratas, atau ditolak.
Kolom "Hasil" dan "Catatan" disusun dengan bantuan LLM dan belum dicek ulang manual, jadi angka resminya tetap yang di README.
Untuk pertanyaan awam, benar tidaknya sumber teratas ditentukan otomatis dari ada atau tidaknya faktanya di teks.

| Soal    | Jenis   | Pertanyaan                                                                                       | Hasil                                          | Catatan                                                                                                                                                    | Sumber teratas                                              |
|:--------|:--------|:-------------------------------------------------------------------------------------------------|:-----------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------|
| dev-002 | pasal   | Bagaimana tim seleksi harus menjalankan tugasnya, dan boleh dibantu lembaga lain?                | Pasal kembar                                   | Pasal 32 (tim seleksi KPU) isinya sama dengan Pasal 129 acuan (tim seleksi lain di undang-undang yang sama) kecuali nomor rujukan. Jawabannya tetap benar. | Pasal 32 (Undang-Undang Nomor 7 Tahun 2017 tentang)         |
| dev-009 | pasal   | Pemungutan suara di tempat pemberian suara diselenggarakan dalam rapat apa?                      | Jawaban lain yang benar                        | Dua peraturan pemerintah lama mengatur hal yang sama dengan kata berbeda (rapat khusus Panitia Pemungutan Suara).                                          | Pasal 63 (Peraturan Pemerintah Nomor 1 Tahun 1976)          |
| dev-014 | pasal   | Sekretariat Bawaslu bertanggung jawab kepada siapa dan apa tugasnya?                             | Kesalahan sistem                               | Pasal terkait yang ditemukan membahas tanggung jawab administrasi, bukan 'kepada siapa' sekretariat bertanggung jawab.                                     | Pasal 101 (Peraturan Bawaslu Nomor 3 Tahun 2022 ten)        |
| dev-031 | pasal   | Kapan PPS dibentuk dan kapan dibubarkan?                                                         | Peraturan lebih baru                           | PKPU 8/2022 menyebut 6 bulan, acuan (PKPU 3/2015) menyebut 7 bulan. Jawaban sistem memakai aturan yang lebih baru. Tahun peraturan harus terlihat.         | Pasal 15 (Peraturan KPU Nomor 8 Tahun 2022 tentang)         |
| dev-043 | pasal   | Sekretariat Panwaslu Kabupaten atau Kota bertanggung jawab kepada siapa dan dipimpin oleh siapa? | Kesalahan sistem                               | Tingkat salah: sekretariat Panwaslu kecamatan, bukan kabupaten atau kota.                                                                                  | Pasal 101 (Peraturan Bawaslu Nomor 1 Tahun 2021 ten)        |
| dev-a01 | awam    | Berapa usia minimal untuk memilih?                                                               | Tidak ditemukan (sumber teratas tidak relevan) | Skor keyakinan 1.704. Sumber teratas (Pasal 1 butir 4) tidak memuat faktanya, jadi menolak di sini wajar; masalahnya di retrieval.                         | Pasal 1 butir 4 (Peraturan Bawaslu Nomor 10 Tahun 2016 te)  |
| dev-a04 | awam    | Siapa yang menentukan tanggal pencoblosan?                                                       | Ditolak keliru (sumber teratas benar)          | Skor keyakinan 0.465 di bawah ambang, padahal sumber teratas (Pasal 46) memuat faktanya.                                                                   | Pasal 46 (Undang-Undang Nomor 23 Tahun 2003 tentan)         |
| dev-a05 | awam    | Pencoblosan dilakukan pada hari apa?                                                             | Tidak ditemukan (sumber teratas tidak relevan) | Skor keyakinan 2.733. Sumber teratas (Pasal 41) tidak memuat faktanya, jadi menolak di sini wajar; masalahnya di retrieval.                                | Pasal 41 (Peraturan Pemerintah Nomor 9 Tahun 1954 )         |
| dev-a06 | awam    | Apa saja tahapan penyelenggaraan pemilu?                                                         | Jawaban lain yang benar                        | Fakta yang dicari muncul di tiga sumber teratas, tetapi dari peraturan lain, bukan Pasal acuan.                                                            | Pasal 3 (Peraturan KPU Nomor 7 Tahun 2017 tentang)          |
| dev-a07 | awam    | Berapa umur minimal untuk jadi anggota KPU?                                                      | Kesalahan sistem (salah subjek)                | Yang ditemukan syarat anggota PPK, PPS, dan KPPS (UU 7/2017 Pasal 72), bukan syarat anggota KPU (Pasal 21).                                                | Pasal 72 (Undang-Undang Nomor 7 Tahun 2017 tentang)         |
| dev-a11 | awam    | Apa yang dimaksud dengan masa tenang?                                                            | Ditolak keliru (sumber teratas benar)          | Skor keyakinan 1.649 di bawah ambang, padahal sumber teratas (Pasal 1 butir 36) memuat faktanya.                                                           | Pasal 1 butir 36 (Undang-Undang Nomor 7 Tahun 2017 tentang) |

## Pola yang terlihat

1. Kegagalan paling banyak di pertanyaan awam. Dari daftar di atas, 2 pertanyaan ditolak padahal sumber teratasnya sudah benar
   (skor reranker rendah untuk kalimat pendek dan kosakata sehari-hari), dan 2 ditolak karena sumber teratasnya memang tidak relevan (masalah retrieval, menolak di sini wajar).
   Kalibrasi ambang tidak bisa menyelamatkan kelompok pertama tanpa membuat lebih banyak pertanyaan di luar topik lolos.
2. Banyak Pasal hampir sama antar peraturan dan antar tahun, sehingga pertanyaan tanpa tahun atau tingkat lembaga punya lebih dari satu jawaban sah.
3. Kesalahan sistem umumnya salah lembaga (KPU, Bawaslu, PPK/PPS/KPPS) atau salah tingkat (kecamatan atau kabupaten).

## Ide perbaikan

- Reranker lebih kuat (BGE reranker v2 m3; unduhan modelnya terputus sehingga belum dievaluasi).
- Filter lunak dari lembaga dan tingkat wilayah yang disebut dalam pertanyaan.
- Skor keyakinan yang tidak hanya dari reranker (misalnya dengan kesepakatan antar retriever), diuji di set uji.
- Tampilkan tahun peraturan di setiap sumber (sudah ada) dan tambahkan status berlaku di data.
