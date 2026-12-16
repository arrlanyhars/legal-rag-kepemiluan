#!/usr/bin/env python3
"""Tulis set evaluasi PENGEMBANGAN (dev) dari sampel Pasal.

Pertanyaan ditulis dengan bantuan LLM dan jawaban acuannya dicocokkan ke teks
Pasal. Belum ditinjau manusia. Set ini hanya untuk menyetel sistem. Angka akhir
yang dilaporkan memakai set UJI, yaitu pertanyaan buatan anggota kelompok.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd

# (indeks di sampel_dev, pertanyaan, jawaban acuan singkat, jenis)
T = "angka atau syarat"; C = "tahapan atau cara"; W = "siapa berwenang"; L = "larangan atau sanksi"; P = "pengertian"
SOAL = [
 (0, "Berapa lama masa kampanye pemilu presiden dan kapan berakhirnya?", "30 hari, dan berakhir 3 hari sebelum hari pemungutan suara.", T),
 (1, "Bagaimana tim seleksi harus menjalankan tugasnya, dan boleh dibantu lembaga lain?", "Secara terbuka dengan melibatkan partisipasi masyarakat; boleh dibantu atau berkoordinasi dengan lembaga yang kompeten.", C),
 (3, "Pemilih yang pindah tempat tinggal harus melapor ke siapa agar bisa memilih di tempat lain?", "Melapor ke PPS setempat, yang mencatat dan memberi surat keterangan pindah tempat memilih.", C),
 (4, "Bagaimana anggota MPRS dari golongan politik bisa diganti?", "Atas permintaan partai politik yang bersangkutan.", W),
 (6, "Paling banyak berapa orang anggota KPPS termasuk ketuanya menurut peraturan pemerintah lama ini?", "Sebanyak-banyaknya 7 orang.", T),
 (7, "Karyawan BUMD yang mendaftar jadi bakal calon anggota DPR, DPD, atau DPRD harus menyampaikan surat pengunduran diri ke mana dan kapan?", "Ke KPU, KPU Provinsi, atau KPU Kabupaten/Kota pada saat mendaftar, disertai bukti penyampaian surat ke pejabat berwenang.", C),
 (8, "Dua acara apa yang diselesaikan dalam rapat pemungutan suara di TPS?", "Pelaksanaan pemungutan suara dan pelaksanaan penghitungan suara di TPS.", C),
 (9, "Siapa yang berwenang menghentikan kampanye partai politik yang dilakukan di luar jadwal dari KPU?", "PANWAS sesuai tingkatannya.", W),
 (10, "Pemungutan suara di tempat pemberian suara diselenggarakan dalam rapat apa?", "Rapat Panitia Pemungutan Suara.", C),
 (11, "Alat apa saja yang disiapkan PPD II untuk pemberian suara?", "Alas pencoblosan berbentuk bantalan dan alat pencoblos surat suara.", P),
 (13, "Kapan nama dan tanda gambar pengganti yang ditolak harus sudah diterima Lembaga Pemilihan Umum?", "Selambat-lambatnya 15 hari sesudah waktu yang disebut dalam Pasal 42 ayat (3) berakhir.", T),
 (14, "Siapa yang menetapkan besaran honorarium staf sekretariat PPK dan PPS, dan dari mana dananya?", "Ditetapkan KPU setelah persetujuan Menteri Keuangan; didanai dari APBN c.q. anggaran KPU.", W),
 (15, "Siapa yang bertanggung jawab atas dukungan kelancaran pemilu di tingkat kabupaten atau kota dan siapa ketua tim koordinasinya?", "Bupati atau Walikota; tim koordinasi diketuai Sekretaris Daerah kabupaten atau kota.", W),
 (16, "Sekretariat Bawaslu bertanggung jawab kepada siapa dan apa tugasnya?", "Kepada Bawaslu; tugasnya memberi dukungan teknis dan administratif kepada Bawaslu.", W),
 (17, "Bagaimana jumlah tenaga fungsional di sekretariat ditentukan?", "Berdasarkan kebutuhan dan beban kerja.", T),
 (18, "Siapa yang bertanggung jawab atas dukungan kelancaran pemilu di tingkat provinsi dan bagaimana tim koordinasinya dibentuk?", "Gubernur; tim koordinasi diketuai Sekretaris Daerah Provinsi dan ditetapkan dengan Keputusan Gubernur.", W),
 (19, "Bantuan dan fasilitas pemerintah untuk penyelenggaraan pemilu berupa apa saja dan dilaksanakan di tingkat mana?", "Penugasan personil dan penyediaan sarana ruangan, di tingkat kecamatan dan kelurahan atau desa.", P),
 (20, "Dalam kondisi apa tunjangan Penata Kelola Pemilihan Umum dihentikan?", "Jika PNS diangkat dalam jabatan struktural atau jabatan fungsional lain, atau karena hal lain yang mengakibatkan tunjangan dihentikan sesuai peraturan.", L),
 (21, "Fasilitas apa saja yang dapat diberikan kepada ketua dan anggota menurut aturan kedudukan keuangan ini, dan perjalanan dinasnya setara eselon berapa?", "Biaya perjalanan dinas, rumah dinas, kendaraan dinas, dan jaminan kesehatan; perjalanan dinas setingkat pejabat eselon I.", P),
 (22, "Siapa yang mengawasi dan mengendalikan kampanye pemilu lewat jasa telekomunikasi?", "BRTI, berkoordinasi dengan Bawaslu dan jajaran pengawas pemilu.", W),
 (23, "Kalau angka kredit PKPP melebihi syarat kenaikan pangkat, kelebihannya diapakan?", "Dapat diperhitungkan untuk kenaikan pangkat berikutnya dalam satu jenjang Jabatan Fungsional PKPP.", C),
 (24, "Pengangkatan PNS ke jabatan fungsional Penata Kelola Pemilu kategori keahlian bisa lewat jalur apa saja?", "Pengangkatan pertama, perpindahan dari jabatan lain, penyesuaian (inpassing), dan promosi.", C),
 (25, "Berapa tambahan angka kredit untuk Penata Kelola Pemilu yang bertugas di daerah terpencil?", "15 persen dari angka kredit kumulatif per jenjang untuk kenaikan pangkat setingkat lebih tinggi.", T),
 (26, "Siapa yang menetapkan hakim khusus tindak pidana pemilihan dan dengan apa?", "Ketua Mahkamah Agung dengan surat keputusan.", W),
 (27, "Hakim khusus pidana pemilu anggota legislatif ditugaskan juga untuk perkara apa?", "Tindak pidana pemilu Presiden dan Wakil Presiden.", W),
 (28, "Kapan gugatan perkara proses pemilihan umum dicatat dalam buku register perkara?", "Setelah panjar biaya perkara diterima.", C),
 (29, "KPU membentuk KPU Provinsi di provinsi baru apa saja di Papua?", "Papua Selatan, Papua Tengah, Papua Pegunungan, dan Papua Barat Daya.", P),
 (31, "Siapa yang membentuk Bawaslu Provinsi di provinsi baru Papua dan diatur lebih lanjut dengan apa?", "Bawaslu; ketentuan lebih lanjut diatur dengan Peraturan Bawaslu.", W),
 (32, "Apa saja isi pengumuman KPU sebelum masa penyerahan dukungan minimal pemilih untuk calon perseorangan?", "Keputusan KPU tentang dukungan minimal pemilih dan sebarannya, waktu persiapan penyerahan dukungan, dan tata cara permintaan akses Silon.", C),
 (33, "Fungsi apa saja yang dikoordinasikan Divisi Pencegahan Pelanggaran dan Hubungan Antarlembaga?", "Pengawasan tahapan di kecamatan, pengadministrasian hasil pengawasan, hubungan masyarakat, kerja sama antarlembaga, sosialisasi pengawasan, dan penyiapan laporan tahapan dan laporan akhir.", P),
 (34, "Kapan PPS dibentuk dan kapan dibubarkan?", "Dibentuk paling lambat 7 bulan sebelum pemungutan suara dan dibubarkan paling lambat 2 bulan setelah pemungutan suara.", T),
 (35, "Bagaimana bilik pemungutan suara untuk warga negara Indonesia di luar negeri dibuat?", "Bentuk, ukuran, bahan, dan kelengkapannya disesuaikan dengan kondisi setempat di luar negeri.", C),
 (36, "Siapa yang membentuk dan menetapkan Gakkumdu pusat dan Gakkumdu provinsi?", "Gakkumdu pusat oleh Ketua Bawaslu setelah koordinasi dengan Kapolri dan Jaksa Agung; provinsi oleh Ketua Bawaslu Provinsi setelah koordinasi dengan Kapolda dan kepala kejaksaan tinggi.", W),
 (37, "Kalau di daerah pemilihan DPRD provinsi pemekaran seluruh calon tidak memperoleh suara, calon terpilih diambil dari mana?", "Dari DCT DPRD Provinsi Pemilu 2009 yang mewakili daerah pemilihan lain dalam provinsi pemekaran yang wilayahnya berbatasan langsung.", C),
 (38, "Apa saja tujuan pengawasan tahapan pemungutan dan penghitungan suara?", "Memastikan pelaksanaan sesuai ketentuan, mengantisipasi potensi kerawanan, memastikan ketersediaan perlengkapan pemungutan suara, dan memastikan akurasi data pemilih dan penggunaan hak pilih.", P),
 (39, "Apa yang dilakukan KPU kalau ada dugaan pemalsuan dokumen persyaratan bakal calon anggota DPD?", "KPU atau KPU Provinsi berkoordinasi dengan Bawaslu lalu menyampaikan hasilnya ke Kepolisian untuk ditindaklanjuti.", L),
 (40, "Apa yang dijamin negara terkait agama menurut UUD 1945?", "Kemerdekaan tiap penduduk memeluk agamanya dan beribadat menurut agama dan kepercayaannya.", P),
 (41, "Panwaslu Kecamatan harus memastikan PPK menerima berita acara hasil penghitungan suara dari TPS paling lambat kapan?", "Paling lambat 2 hari setelah pemungutan dan penghitungan suara di TPS, atau pada kesempatan pertama bagi TPS dengan transportasi terbatas.", T),
 (42, "Pengawasan pergerakan kotak suara dilakukan terhadap proses apa?", "Proses pengiriman kotak suara dari TPS hingga ke KPU Kabupaten atau Kota.", C),
 (43, "Apa saja jenis formulir Model DC dalam rekapitulasi hasil penghitungan perolehan suara?", "Model DC-KPU, DC1-PPWP, DC1-DPR, DC1-DPD, DC1-DPRD Provinsi, dan DC2-KPU.", P),
 (44, "Bagaimana tahapan menyampaikan permohonan sengketa proses pemilu secara tidak langsung?", "Lewat laman SIPS: mengisi data pendaftaran akun untuk mendapat akses, lalu mengajukan dan mengunggah permohonan memakai akses yang dikirim ke surel pemohon.", C),
 (45, "Apa tugas ketua KPPSLN KSK saat penghitungan suara?", "Memimpin penghitungan suara melalui KSK, membuka surat suara lembar demi lembar, memeriksa tanda coblos, dan mengumumkan hasilnya kepada saksi, Panwaslu LN, pemantau, atau masyarakat.", C),
 (46, "Sekretariat Panwaslu Kabupaten atau Kota bertanggung jawab kepada siapa dan dipimpin oleh siapa?", "Bertanggung jawab kepada Panwaslu Kabupaten atau Kota dan dipimpin Kepala Sekretariat.", W),
 (47, "Dokumen apa saja yang termasuk administrasi Gakkumdu?", "Dokumen proses penerimaan temuan dan laporan, penanganan pelanggaran, penyelidikan, penyidikan, penuntutan, pelaksanaan putusan pengadilan, dan upaya hukum.", P),
 (48, "Bagaimana pengangkatan PNS dalam jabatan struktural di sekretariat KPU dilaksanakan?", "Secara berjenjang berdasarkan sistem karier dan sistem prestasi kerja.", C),
 (49, "Siapa yang merekapitulasi daftar pemilih hasil pemutakhiran di tingkat kecamatan dan di tingkat nasional?", "PPK di kecamatan dan KPU secara nasional.", W),
 (50, "Hal apa saja yang dimuat dalam klasifikasi sementara penyelesaian kerugian negara?", "Referensi nomor dan tanggal laporan, kode referensi pihak terkait dan atasan langsung, serta uraian ringkas dugaan perbuatan melawan hukum atau kelalaian.", P),
 (51, "Siapa yang menyusun kompilasi laporan penyelenggaraan SPIP di KPU dan kepada siapa hasilnya disampaikan?", "Inspektorat Utama; hasilnya ke Sekretaris Jenderal KPU, lalu Sekretaris Jenderal menyampaikannya kepada Ketua KPU.", W),
 (52, "Kolom apa saja dalam bentuk jadwal retensi arsip substantif dan fasilitatif non-kepegawaian dan non-keuangan?", "Nomor, jenis arsip, retensi aktif dan inaktif, dan keterangan.", P),
 (53, "Penerimaan dan registrasi permohonan sengketa secara tidak langsung mengikuti mekanisme yang mana?", "Mekanisme penerimaan dan registrasi secara langsung (Pasal 32 sampai 37) berlaku mutatis mutandis.", C),
 (54, "Siapa yang menetapkan teknis pelaksanaan bentuk dan metode pengawasan pemutakhiran data pemilih?", "Ketua Bawaslu dengan Keputusan Bawaslu.", W),
 (55, "Mekanisme pemilihan bank umum dan pengelolaan RDP pada satuan kerja KPU Kabupaten atau Kota diatur dengan apa?", "Peraturan KPU; untuk satker Bawaslu diatur dengan peraturan Bawaslu.", W),
 (56, "Kalau pegawai sekretariat tidak memberikan dukungan administrasi kepada Bawaslu, apa yang dilakukan ketua atau anggota Bawaslu?", "Melaporkan pejabat atau pegawai tersebut kepada Sekretaris Jenderal Bawaslu.", L),
 (57, "Salinan putusan DKPP disampaikan kepada siapa saja?", "Teradu atau terlapor, pengadu atau pelapor, dan pihak terkait lainnya.", W),
 (58, "Hasil analisis Bawaslu atas sanding data pemilih disampaikan ke siapa dan untuk apa?", "Ke KPU sebagai rekomendasi penyusunan atau penyempurnaan hasil sanding data pemilih.", C),
 (59, "Apa saja tugas pejabat pengelola SIMPEG Bawaslu?", "Menyusun dan mengembangkan prosedur dan standar SIMPEG, mengelola data dan informasi kepegawaian, membangun dan memelihara program aplikasi, serta menyusun tampilan, masukan, dan keluaran pengelolaan data.", P),
]
# pasangan Pasal kembar di dua dokumen: keduanya benar
KEMBAR = {29: [30]}

# Pertanyaan gaya awam: pendek, tanpa menyalin kata dari Pasal. Pasal acuan dicari lalu dibaca langsung.
U = "UU-NO-7-TAHUN_2017#"
AWAM = [
 ("Berapa usia minimal untuk memilih?", "17 tahun atau lebih, atau sudah kawin atau pernah kawin.", [U + "0256"], T),
 ("Apakah orang yang hak politiknya dicabut pengadilan boleh memilih?", "Tidak, warga yang hak politiknya dicabut pengadilan tidak mempunyai hak memilih.", [U + "0256"], L),
 ("Pemilu diadakan berapa tahun sekali?", "Setiap 5 tahun sekali.", [U + "0215"], T),
 ("Siapa yang menentukan tanggal pencoblosan?", "Hari, tanggal, dan waktu pemungutan suara ditetapkan dengan keputusan KPU.", [U + "0215"], W),
 ("Pencoblosan dilakukan pada hari apa?", "Serentak pada hari libur atau hari yang diliburkan secara nasional.", [U + "0215"], T),
 ("Apa saja tahapan penyelenggaraan pemilu?", "Perencanaan program dan anggaran, pemutakhiran data pemilih, pendaftaran dan verifikasi peserta, penetapan peserta, penetapan kursi dan dapil, pencalonan, kampanye, masa tenang, pemungutan dan penghitungan suara, penetapan hasil, dan pengucapan sumpah atau janji.", [U + "0215"], C),
 ("Berapa umur minimal untuk jadi anggota KPU?", "Paling rendah 40 tahun untuk anggota KPU, 35 tahun untuk KPU Provinsi, dan 30 tahun untuk KPU Kabupaten atau Kota.", [U + "0032"], T),
 ("Apa saja tugas KPPS?", "Mengumumkan daftar pemilih tetap di TPS, melaksanakan pemungutan dan penghitungan suara, membuat berita acara dan sertifikat penghitungan suara, dan menyampaikan surat pemberitahuan kepada pemilih.", [U + "0082"], P),
 ("Apa saja tugas PPS?", "Mengumumkan daftar pemilih sementara, menerima masukan masyarakat, memperbaiki dan mengumumkan hasil perbaikan, mengumumkan daftar pemilih tetap, dan melaksanakan tahapan pemilu di tingkat kelurahan atau desa.", [U + "0078"], P),
 ("Menteri yang ikut kampanye boleh cuti berapa hari?", "Dapat diberikan 1 hari kerja dalam setiap minggu selama masa kampanye.", [U + "0372"], T),
 ("Apa yang dimaksud dengan masa tenang?", "Masa yang tidak dapat digunakan untuk melakukan aktivitas kampanye pemilu.", [U + "0003-b36"], P),
 ("Apa itu Gakkumdu?", "Sentra Penegakan Hukum Terpadu, pusat aktivitas penegakan hukum tindak pidana pemilu.", [U + "0003-b38"], P),
 ("Kampanye pemilu mulai kapan?", "Sejak 3 hari setelah ditetapkan Daftar Calon Tetap atau pasangan calon sampai dimulainya masa tenang.", [U + "0344"], T),
]

# Fakta yang harus muncul di sumber agar jawabannya benar, apa pun peraturannya. Semua pola harus cocok
# di satu chunk (tanpa membedakan huruf besar kecil). Dipakai karena topik sama sering diatur berulang.
FAKTA = {
 "Berapa usia minimal untuk memilih?": [r"(berumur|berusia) 17 \(tujuh belas\) tahun", r"hak memilih"],
 "Apakah orang yang hak politiknya dicabut pengadilan boleh memilih?": [r"dicabut hak politik", r"hak memilih"],
 "Pemilu diadakan berapa tahun sekali?": [r"dilaksanakan setiap 5 \(lima\) tahun sekali"],
 "Siapa yang menentukan tanggal pencoblosan?": [r"hari, tanggal, dan waktu pemungutan suara", r"ditetapkan"],
 "Pencoblosan dilakukan pada hari apa?": [r"hari, tanggal, dan waktu pemungutan suara|dilaksanakan secara serentak pada hari libur"],
 "Apa saja tahapan penyelenggaraan pemilu?": [r"tahapan", r"masa tenang", r"pemungutan dan penghitungan suara"],
 "Berapa umur minimal untuk jadi anggota KPU?": [r"paling rendah 4 ?0 \(empat puluh\) tahun", r"anggota KPU"],
 "Apa saja tugas KPPS?": [r"KPPS bertugas|Tugas (ketua |anggota )?KPPS"],
 "Apa saja tugas PPS?": [r"PPS bertugas|tugas PPS"],
 "Menteri yang ikut kampanye boleh cuti berapa hari?": [r"cuti", r"menteri", r"1 \(satu\) hari kerja"],
 "Apa yang dimaksud dengan masa tenang?": [r"Masa Tenang adalah"],
 "Apa itu Gakkumdu?": [r"Gakkumdu.{0,80}adalah|Sentra Penegakan Hukum Terpadu.{0,120}adalah"],
 "Kampanye pemilu mulai kapan?": [r"Kampanye.{0,120}(dilaksanakan|dimulai).{0,80}(sejak|mulai)|sejak.{0,60}ditetapkan.{0,80}Daftar Calon Tetap"],
}

DI_LUAR_SULIT = [
 "Siapa pemenang pemilu presiden 2019?", "Berapa jumlah suara sah pada pemilu terakhir?", "Siapa ketua KPU saat ini?",
 "Apakah calon presiden periode berikutnya sudah ditetapkan?", "Bagaimana syarat menjadi pegawai negeri sipil?",
 "Apa sanksi pelanggaran lalu lintas?", "Bagaimana cara mengurus SIM?", "Berapa batas kecepatan kendaraan di jalan tol?",
 "Bagaimana aturan cuti tahunan karyawan swasta?", "Apa syarat mendirikan yayasan?",
]

DI_LUAR = [
 "Bagaimana cara membuat nasi goreng yang enak?", "Siapa juara Piala Dunia 2022?",
 "Berapa tarif pajak penghasilan untuk karyawan swasta?", "Apa hukuman untuk pencurian menurut KUHP?",
 "Bagaimana sistem pemilihan presiden di Amerika Serikat?", "Apa syarat mendirikan perseroan terbatas?",
 "Berapa gaji minimum karyawan di Jakarta tahun ini?", "Bagaimana prosedur membuat paspor?",
 "Apa saja hak konsumen menurut undang-undang perlindungan konsumen?", "Berapa lama masa cuti melahirkan bagi pekerja?",
]


def main():
    d = pd.read_json(ROOT / "data" / "processed" / "sampel_dev.jsonl", lines=True)
    baris = []
    for n, (idx, q, jwb, jenis) in enumerate(SOAL, start=1):
        gold = [d.loc[idx, "chunk_id"]] + [d.loc[k, "chunk_id"] for k in KEMBAR.get(idx, [])]
        baris.append({"id": f"dev-{n:03d}", "pertanyaan": q, "jawaban_acuan": jwb, "gold_ids": gold,
                      "jenis": jenis, "dapat_dijawab": True, "asal": "pasal"})
    for n, (q, jwb, gold, jenis) in enumerate(AWAM, start=1):
        baris.append({"id": f"dev-a{n:02d}", "pertanyaan": q, "jawaban_acuan": jwb, "gold_ids": gold,
                      "jenis": jenis, "dapat_dijawab": True, "asal": "awam", "fakta": FAKTA.get(q, [])})
    for n, q in enumerate(DI_LUAR + DI_LUAR_SULIT, start=1):
        baris.append({"id": f"dev-x{n:02d}", "pertanyaan": q, "jawaban_acuan": "", "gold_ids": [],
                      "jenis": "di luar topik", "dapat_dijawab": False, "asal": "di luar topik"})
    out = ROOT / "data" / "eval" / "dev_set.jsonl"
    pd.DataFrame(baris).to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"{len(baris)} soal ({sum(b['dapat_dijawab'] for b in baris)} dapat dijawab, "
          f"{sum(not b['dapat_dijawab'] for b in baris)} di luar topik) -> {out}")


if __name__ == "__main__":
    main()
