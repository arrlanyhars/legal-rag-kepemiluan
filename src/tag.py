"""Tag topik peraturan, ditentukan dari kata di judulnya.

Hanya keterangan untuk pembaca, tidak dipakai untuk mencari atau menyaring.
Satu peraturan bisa punya lebih dari satu tag.
"""
import re

ATURAN = {
    "pencalonan": r"pencalonan|bakal calon|pasangan calon|calon anggota|perseorangan|verifikasi partai|partai politik peserta|peserta pemilihan|peserta pemilu|seleksi calon",
    "kampanye": r"kampanye|alat peraga|iklan",
    "dana kampanye": r"dana kampanye",
    "data pemilih": r"data pemilih|daftar pemilih|pemutakhiran",
    "pemungutan dan penghitungan suara": r"pemungutan|penghitungan|rekapitulasi|pemberian suara",
    "hasil dan calon terpilih": r"calon terpilih|perolehan kursi|penetapan hasil|pengganti(an)? antarwaktu|pergantian antarwaktu|pengisian keanggotaan",
    "logistik": r"logistik|perlengkapan|surat suara|pengadaan",
    "daerah pemilihan": r"daerah pemilihan|alokasi kursi",
    "tahapan dan jadwal": r"tahapan|jadwal",
    "pengawasan": r"pengawasan",
    "sengketa dan pelanggaran": r"sengketa|pelanggaran|tindak pidana|gugatan|hakim|temuan|laporan dugaan|gakkumdu|penegakan hukum|penanganan",
    "kode etik": r"kode etik|dewan kehormatan",
    "organisasi dan kepegawaian": r"organisasi|tata kerja|sekretariat|pegawai|jabatan|tunjangan|kedudukan keuangan|angka kredit|badan adhoc|seleksi anggota|pembentukan|gedung|keprotokolan|gratifikasi|berbasis elektronik|tenaga pakar|dukungan kelancaran|bantuan dan fasilitas|sistem laporan",
    "keuangan dan administrasi": r"anggaran|keuangan|arsip|sistem pengendalian|kerugian negara|informasi publik|naskah dinas|barang milik|uang penghargaan|uang kompensasi",
    "partisipasi dan sosialisasi": r"sosialisasi|partisipasi|pendidikan pemilih|pemantau",
}


def tag_domain(judul: str) -> list[str]:
    teks = str(judul or "").lower()
    if teks.startswith("uud"):
        return ["dasar hukum"]
    # pakai bagian setelah "tentang" supaya jenis peraturan tidak ikut terbaca
    isi = teks.split(" tentang ", 1)[-1]
    hasil = [nama for nama, pola in ATURAN.items() if re.search(pola, isi)]
    if "dana kampanye" in hasil and isi.count("kampanye") == isi.count("dana kampanye"):
        hasil.remove("kampanye")
    if not hasil and re.search(r"pemilihan (umum|gubernur|presiden|kepala daerah|anggota)", isi):
        return ["penyelenggaraan pemilu"]
    return hasil or ["umum"]
