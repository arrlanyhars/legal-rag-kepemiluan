#!/usr/bin/env python3
"""Buat lembar kerja Excel untuk anggota kelompok menulis pertanyaan evaluasi.

Isi: sheet Petunjuk, lima sheet Anggota (masing-masing 20 Pasal untuk dibuatkan
pertanyaan), dan satu sheet pertanyaan di luar topik. Pasal diambil dari sampel
'uji' (src/sampling.py), yang tidak dipakai untuk menyetel sistem.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

N_ANGGOTA = 5
JENIS = ["angka atau syarat", "tahapan atau cara", "siapa berwenang", "larangan atau sanksi", "pengertian"]
GARIS = Side(style="thin", color="BBBBBB")
BORDER = Border(left=GARIS, right=GARIS, top=GARIS, bottom=GARIS)
HEADER = PatternFill("solid", fgColor="1F4E78")
ISI = PatternFill("solid", fgColor="FFF2CC")
ABU = PatternFill("solid", fgColor="F2F2F2")

PETUNJUK = [
    ("Lembar kerja pertanyaan evaluasi: Legal RAG (peraturan kepemiluan)", "judul"),
    ("", None),
    ("Kenapa ini perlu", "sub"),
    ("Sistem kita menjawab pertanyaan dengan mencari Pasal yang relevan. Untuk tahu seberapa bagus hasilnya, kita butuh daftar pertanyaan beserta Pasal jawabannya. Daftar itu harus dibuat manusia. Pertanyaan yang kalian tulis di sini TIDAK dipakai untuk menyetel sistem, hanya untuk menilai di akhir, jadi hasilnya jujur.", None),
    ("", None),
    ("Cara mengisi (sekitar 45 menit)", "sub"),
    ("1. Buka sheet atas namamu (Anggota 1 sampai 5). Ada 20 Pasal. Ambil satu sheet saja, jangan tumpang tindih dengan teman.", None),
    ("2. Baca kolom 'Isi Pasal'. Bayangkan orang awam yang bertanya, bukan ahli hukum.", None),
    ("3. Tulis SATU pertanyaan di kolom kuning 'Pertanyaan' yang jawabannya ada di Pasal itu saja.", None),
    ("4. Pakai kata-katamu sendiri. Jangan salin kalimat Pasalnya, dan JANGAN menyebut nomor Pasal atau nama peraturannya. Contoh buruk: 'Apa bunyi Pasal 12?'. Contoh baik: 'Berapa hari sebelum pemungutan suara partai harus mendaftarkan calonnya?'", None),
    ("5. Pilih 'Jenis' dari daftar (klik sel, lalu panah kecil).", None),
    ("6. Tulis 'Jawaban singkat' satu kalimat, berdasarkan isi Pasal, bukan pendapat pribadi.", None),
    ("7. Kalau satu Pasal tidak bisa dijadikan pertanyaan yang jelas (terlalu ruwet, hanya rujukan ke Pasal lain, atau potongannya tidak utuh), tulis SKIP di kolom Pertanyaan dan alasannya di Catatan. Kami ganti Pasalnya.", None),
    ("8. Di sheet 'Di luar topik', tulis 5 pertanyaan yang TIDAK bisa dijawab dari peraturan kepemiluan (lihat contoh di sheet itu). Sistem harus menolak menjawabnya.", None),
    ("", None),
    ("Aturan penting", "sub"),
    ("Tulis pertanyaannya sendiri. Boleh bertanya ke AI untuk memahami istilah yang asing, tetapi kalimat pertanyaannya harus dari kepalamu. Kalau pertanyaan dibuat AI dari Pasal yang sama, katanya akan terlalu mirip dengan Pasal dan sistem terlihat lebih pintar dari aslinya.", None),
    ("", None),
    ("Contoh pengisian (FIKTIF, bukan dari data)", "sub"),
    ("Isi Pasal: 'Pasal 5. Anggota panitia yang berhalangan tetap diganti paling lambat 7 hari sejak berhalangan tetap dinyatakan.'", None),
    ("Pertanyaan: 'Kalau ada panitia yang tidak bisa bertugas lagi, berapa lama penggantinya harus ditetapkan?'", None),
    ("Jenis: angka atau syarat. Jawaban singkat: 'Paling lambat 7 hari sejak berhalangan tetap dinyatakan.'", None),
    ("", None),
    ("Kalau sudah selesai: kirim file ini ke ketua kelompok. Targetnya paling lambat 8 Desember.", "sub"),
]

LUAR_TOPIK = [
    ("Tidak nyambung sama sekali", "Bagaimana cara membuat nasi goreng yang enak?"),
    ("Tidak nyambung sama sekali", "Siapa juara Piala Dunia 2022?"),
    ("Dekat topik hukum tapi bukan kepemiluan", "Berapa tarif pajak penghasilan untuk karyawan swasta?"),
    ("Dekat topik hukum tapi bukan kepemiluan", "Apa hukuman untuk pencurian menurut KUHP?"),
    ("Dekat topik pemilu tapi di luar peraturan ini", "Bagaimana sistem pemilihan presiden di Amerika Serikat?"),
]


def lebar(ws, ukuran):
    for huruf, w in ukuran.items():
        ws.column_dimensions[huruf].width = w


def sheet_anggota(wb, nomor, df):
    ws = wb.create_sheet(f"Anggota {nomor}")
    kolom = ["No", "ID", "Peraturan", "Pasal", "Isi Pasal", "Pertanyaan", "Jenis", "Jawaban singkat", "Catatan"]
    ws.append(kolom)
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), HEADER
        c.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
        c.border = BORDER
    for i, r in enumerate(df.itertuples(), start=1):
        ws.append([i, r.chunk_id, r.judul, r.pasal, r.teks, None, None, None, None])
    dv = DataValidation(type="list", formula1='"' + ",".join(JENIS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"G2:G{len(df) + 1}")
    for row in ws.iter_rows(min_row=2, max_row=len(df) + 1):
        ws.row_dimensions[row[0].row].height = 130
        for c in row:
            c.alignment = Alignment(vertical="top", wrap_text=True)
            c.border = BORDER
            if c.column in (1, 2, 3, 4, 5):
                c.fill = ABU
            if c.column in (6, 7, 8):
                c.fill = ISI
        row[1].font = Font(size=8, color="888888")
    lebar(ws, {"A": 5, "B": 18, "C": 34, "D": 11, "E": 70, "F": 45, "G": 20, "H": 40, "I": 28})
    ws.freeze_panes = "F2"
    ws.row_dimensions[1].height = 28


def main():
    chunks = pd.read_json(ROOT / "data" / "processed" / "sampel_uji.jsonl", lines=True)
    chunks = chunks.sample(frac=1.0, random_state=11).reset_index(drop=True)   # campur jenis antar anggota
    per = len(chunks) // N_ANGGOTA
    wb = Workbook()
    ws = wb.active
    ws.title = "Petunjuk"
    for teks, gaya in PETUNJUK:
        ws.append([teks])
        c = ws.cell(row=ws.max_row, column=1)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if gaya == "judul":
            c.font = Font(bold=True, size=14, color="1F4E78")
        elif gaya == "sub":
            c.font = Font(bold=True, size=11, color="1F4E78")
        elif len(teks) > 110:
            ws.row_dimensions[ws.max_row].height = 15 * (len(teks) // 105 + 1)
    ws.column_dimensions["A"].width = 120
    for k in range(N_ANGGOTA):
        sheet_anggota(wb, k + 1, chunks.iloc[k * per:(k + 1) * per])

    lt = wb.create_sheet("Di luar topik")
    lt.append(["Tulis 5 pertanyaan yang TIDAK bisa dijawab dari peraturan kepemiluan. Sistem harus menolak menjawabnya. Contoh di bawah, jangan dipakai ulang."])
    lt["A1"].font = Font(bold=True)
    lt.append([])
    lt.append(["Nama", "Jenis", "Pertanyaan"])
    for c in lt[3]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), HEADER
    for jenis, contoh in LUAR_TOPIK:
        lt.append(["(contoh)", jenis, contoh])
        for c in lt[lt.max_row]:
            c.fill = ABU
    for k in range(1, N_ANGGOTA + 1):
        for j in range(5):
            lt.append([f"Anggota {k}", None, None])
            for c in lt[lt.max_row][1:]:
                c.fill = ISI
    dv = DataValidation(type="list", formula1='"Tidak nyambung sama sekali,Dekat topik hukum tapi bukan kepemiluan,Dekat topik pemilu tapi di luar peraturan ini"', allow_blank=True)
    lt.add_data_validation(dv)
    dv.add(f"B{4 + len(LUAR_TOPIK)}:B{lt.max_row}")
    lebar(lt, {"A": 14, "B": 42, "C": 90})

    out = ROOT / "lembar_kerja" / "Lembar_Kerja_Evaluasi_Legal_RAG.xlsx"
    wb.save(out)
    print("tersimpan:", out, "| pasal per anggota:", per, "| total", per * N_ANGGOTA)


if __name__ == "__main__":
    main()
