"""Chunking dokumen peraturan per Pasal.

Dataset (Mendeley 8wpjvhh7g2, CC BY 4.0) menyimpan teks sebagai potongan
kalimat. Satu Pasal tersebar di banyak unit, jadi untuk retrieval unit-unit itu
digabung lagi menjadi satu chunk per Pasal. Pasal yang terlalu panjang dipecah
di batas ayat. Dokumen tanpa penanda Pasal (segmentasi sumber gagal) dipotong
dengan jendela per unit supaya tetap bisa dicari.

Setiap chunk membawa jejak asal (dokumen, halaman, baris) dari dataset, jadi
sitasi bisa dicek ke teks sumber.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = next((ROOT / "data_raw").glob("Indonesian legislation*"), ROOT / "data_raw")

MAX_TOKEN = 256        # batas token (IndoBERT) per chunk
MIN_ISI = 8            # isi (tanpa label "Pasal N") lebih pendek dari ini tidak diindeks
JUDUL_BAB_MAKS_UNIT = 3
JUDUL_BAB_MAKS_TOKEN = 25
JENIS = {"PKPU": "Peraturan KPU", "PERBAWASLU": "Peraturan Bawaslu", "UU": "Undang-Undang",
         "PP": "Peraturan Pemerintah", "PERPRES": "Peraturan Presiden", "PERPPU": "Perppu",
         "PERMEN": "Peraturan Menteri", "PERKAP": "Peraturan Kapolri", "UUD": "UUD 1945",
         "TAP MPR": "TAP MPR", "PERMA": "Peraturan Mahkamah Agung", "PERDKPP": "Peraturan DKPP",
         "PERLEMBAGA": "Peraturan Lembaga", "PERBAN": "Peraturan Badan", "PERKPI": "Peraturan KPI"}
JENIS_DARI_NAMA = {"KIP": "Peraturan Komisi Informasi", "PERPPU": "Perppu", "PEREPPU": "Perppu", "PERLEMBAGA": "Peraturan Lembaga",
                   "PERMEN": "Peraturan Menteri", "PERPRES": "Peraturan Presiden", "UU": "Undang-Undang", "PP": "Peraturan Pemerintah"}
KOSONG = re.compile(r"^\s*(cukup jelas\.?|dihapus\.?|dicabut\.?|tidak diatur\.?)\s*$", re.I)


def norm_nama(nama: str) -> str:
    return re.sub(r"\s+", " ", str(nama)).strip()


def rapikan(teks: str) -> str:
    """Rapikan sisa artefak PDF: kata terpotong ('sungguh- sungguh') dan spasi ganda."""
    teks = re.sub(r"(\w)- (\w)", r"\1\2", teks)
    return re.sub(r"\s+", " ", teks).strip()


# judul dokumen
def _judul_dari_teks(path: Path) -> str:
    """Ambil judul 'TENTANG ...' dari blok judul di awal file teks sumber.
    Judulnya huruf kapital, beberapa baris, berhenti di baris yang bukan huruf kapital."""
    if not path.exists():
        return ""
    baris = path.read_text(encoding="utf-8", errors="ignore").splitlines()[:60]
    for i, b in enumerate(baris):
        m = re.match(r"^\s*TENTANG\s*(.*)$", b)
        if not m:
            continue
        bagian = [m.group(1).strip()] if m.group(1).strip() else []
        for lanjut in baris[i + 1:i + 7]:
            s = lanjut.strip()
            if not s or s.upper() != s or s.startswith(("DENGAN RAHMAT", "===")):
                break
            bagian.append(s)
        return rapikan(" ".join(bagian)).capitalize() if bagian else ""
    return ""


def muat_judul(base: Path = RAW) -> dict[str, dict]:
    """Metadata dokumen: jenis dan judul. Kunci memakai nama dokumen yang dinormalisasi spasinya."""
    docs = pd.read_csv(base / "documents.csv")
    units = pd.read_csv(base / "units.csv", usecols=["document_name", "relative_path"]).drop_duplicates()
    rel = {norm_nama(r.document_name): r.relative_path for r in units.itertuples()}
    hasil = {}
    for r in docs.itertuples():
        nama = norm_nama(r.file_name)
        jenis = JENIS.get(str(r.title_block_type))
        if jenis is None:      # jenis tidak terbaca dari blok judul: tebak dari awalan nama berkas
            awal = re.split(r"[_\- ]", norm_nama(r.file_name))[0].upper()
            jenis = JENIS_DARI_NAMA.get(awal, "Peraturan")
        no = r.number_from_title if pd.notna(r.number_from_title) else r.number_from_filename
        th = r.year_from_title if pd.notna(r.year_from_title) else r.year_from_filename
        nomor = "" if pd.isna(no) else f" Nomor {int(no)}"
        tahun = "" if pd.isna(th) else f" Tahun {int(th)}"
        tentang = ""
        if nama in rel:
            bagian = re.split(r"[\\/]", rel[nama])
            tentang = _judul_dari_teks(base / "texts" / bagian[-2] / (Path(bagian[-1]).stem + ".txt"))
        judul = f"{jenis}{nomor}{tahun}" + (f" tentang {tentang}" if tentang else "")
        hasil[nama] = {"jenis": jenis, "judul": judul.strip()}
    return hasil


# pemecahan
def _pecah_teks_panjang(u: dict, max_token: int) -> list[dict]:
    """Satu unit yang sendirian melebihi batas dipecah di batas kalimat/butir."""
    teks = str(u["text_normalized"])
    n = max(int(u["indobert_token_count"]), 1)
    if n <= max_token:
        return [u]
    per_char = n / max(len(teks), 1)
    potongan = re.split(r"(?<=[.;:])\s+", teks)
    hasil, buf, tok = [], [], 0.0
    for p in potongan:
        t = len(p) * per_char
        if buf and tok + t > max_token:
            hasil.append(buf)
            buf, tok = [], 0.0
        buf.append(p)
        tok += t
    if buf:
        hasil.append(buf)
    keluar = []
    for b in hasil:
        s = dict(u)
        s["text_normalized"] = " ".join(b)
        s["indobert_token_count"] = int(sum(len(x) for x in b) * per_char)
        keluar.append(s)
    return keluar


def _pecah(unit_rows: list[dict], max_token: int) -> list[list[dict]]:
    """Kelompokkan unit jadi potongan <= max_token. Titik potong dipilih di pergantian
    ayat kalau ada. Potongan tidak pernah hanya berisi judul Pasal."""
    rata = []
    for u in unit_rows:
        rata.extend(_pecah_teks_panjang(u, max_token))
    kelompok, saat_ini, jumlah = [], [], 0
    for u in rata:
        t = int(u["indobert_token_count"])
        ada_isi = any(x["unit_type"] != "heading_pasal" for x in saat_ini)
        if saat_ini and ada_isi and jumlah + t > max_token:
            idx = next((i for i in range(len(saat_ini) - 1, 0, -1)
                        if saat_ini[i]["ayat_marker"] != saat_ini[i - 1]["ayat_marker"]
                        and any(x["unit_type"] != "heading_pasal" for x in saat_ini[:i])), None)
            if idx:
                kelompok.append(saat_ini[:idx])
                saat_ini = saat_ini[idx:]
                jumlah = sum(int(x["indobert_token_count"]) for x in saat_ini)
            else:
                kelompok.append(saat_ini)
                saat_ini, jumlah = [], 0
        saat_ini.append(u)
        jumlah += t
    if saat_ini:
        kelompok.append(saat_ini)
    return kelompok


def _layak(teks: str, label: str | None) -> bool:
    """Chunk layak diindeks kalau punya isi sungguhan, bukan sekadar 'Pasal N'
    atau 'Cukup jelas'."""
    isi = teks
    if label and isi.startswith(label):
        isi = isi[len(label):]
    isi = isi.strip(" .:")
    return len(isi.split()) >= MIN_ISI and not KOSONG.match(isi)


def _chunk(doc, meta, kelompok, nomor, jenis_chunk, pasal, bab):
    teks = rapikan(" ".join(str(u["text_normalized"]) for u in kelompok))
    return {
        "chunk_id": f"{Path(doc).stem}#{nomor:04d}",
        "dokumen": doc, "judul": meta["judul"], "jenis": meta["jenis"],
        "bab": bab, "pasal": pasal, "jenis_chunk": jenis_chunk,
        "teks": teks, "n_token": int(sum(int(u["indobert_token_count"]) for u in kelompok)),
        "layak_indeks": _layak(teks, pasal),
        "halaman_awal": int(kelompok[0]["page_number"]), "baris_awal": int(kelompok[0]["line_start"]),
        "halaman_akhir": int(kelompok[-1]["page_number"]), "baris_akhir": int(kelompok[-1]["line_end"]),
        "unit_id_awal": int(kelompok[0]["unit_id"]),
    }


# definisi (Pasal 1)
def _butir_definisi(teks: str) -> list[tuple[int, str]]:
    """Pecah teks Pasal 1 menjadi butir bernomor berurutan ('1. ...', '2. ...').
    Hanya batas dengan nomor yang berurutan dan diikuti huruf kapital yang dianggap butir baru,
    supaya angka di dalam kalimat ('Nomor 12. Dalam ...') tidak memotong salah tempat."""
    posisi, mulai, n = [], 0, 1
    while True:
        m = re.compile(rf"(?<![\w.]){n}\.\s+(?=[A-Z])").search(teks, mulai)
        if not m:
            break
        posisi.append((n, m.start(), m.end()))
        mulai, n = m.end(), n + 1
    if len(posisi) < 3:
        return []
    butir = []
    for i, (nomor, awal, isi_awal) in enumerate(posisi):
        akhir = posisi[i + 1][1] if i + 1 < len(posisi) else len(teks)
        butir.append((nomor, teks[isi_awal:akhir].strip(), awal))
    return [(n, t, a) for n, t, a in butir]


def pecah_definisi(chunks: list[dict]) -> list[dict]:
    """Ganti chunk-chunk Pasal 1 (ketentuan umum) dengan satu chunk per butir definisi.

    Chunk definisi diberi id '<id chunk pertama>-b<nomor>' dan jenis_chunk 'definisi'. Chunk lain tidak
    berubah, jadi id yang sudah dipakai (set evaluasi, lembar kerja) tetap berlaku."""
    keluar, i = [], 0
    while i < len(chunks):
        c = chunks[i]
        if c["jenis_chunk"] == "pasal" and str(c["pasal"]).rstrip(".") == "Pasal 1":
            j = i
            while j + 1 < len(chunks) and chunks[j + 1]["jenis_chunk"] == "pasal" \
                    and chunks[j + 1]["dokumen"] == c["dokumen"] and str(chunks[j + 1]["pasal"]).rstrip(".") == "Pasal 1":
                j += 1
            grup = chunks[i:j + 1]
            gabung, batas = "", []
            for g in grup:
                batas.append(len(gabung))
                gabung += g["teks"] + " "
            butir = _butir_definisi(gabung)
            if butir:
                for nomor, isi, awal in butir:
                    sumber = grup[max(k for k, b in enumerate(batas) if b <= awal)]
                    label = f"Pasal 1 butir {nomor}"
                    teks = f"{label} {isi}"
                    keluar.append({**sumber, "chunk_id": f"{c['chunk_id']}-b{nomor}", "pasal": label, "jenis_chunk": "definisi",
                                   "teks": teks, "n_token": max(1, int(len(teks.split()) * 1.9)),
                                   "layak_indeks": _layak(teks, label)})
                i = j + 1
                continue
        keluar.append(c)
        i += 1
    return keluar


# inti
def chunk_dari_unit(u: pd.DataFrame, judul: dict, max_token: int = MAX_TOKEN) -> pd.DataFrame:
    """Bangun chunk dari tabel unit (kolom seperti units.csv)."""
    u = u.sort_values(["document_name", "page_number", "line_start", "unit_id"])
    semua = []
    for doc, g in u.groupby("document_name", sort=True):
        meta = judul.get(norm_nama(doc), {"jenis": "Peraturan", "judul": Path(doc).stem})
        rows = g.to_dict("records")
        nomor = 0
        if not any(r["unit_type"] == "heading_pasal" for r in rows):
            isi = [r for r in rows if r["unit_type"] == "body"]
            for k in _pecah(isi, max_token):
                nomor += 1
                semua.append(_chunk(doc, meta, k, nomor, "jendela", None, _s(k[0]["bab_marker"])))
            continue

        saat_ini: list[dict] = []
        label, bab, jenis_chunk = None, None, "pembukaan"
        judul_bab_sisa = 0           # berapa unit lagi yang masih dianggap judul BAB

        def tutup():
            nonlocal nomor, saat_ini
            for k in (_pecah(saat_ini, max_token) if saat_ini else []):
                nomor += 1
                semua.append(_chunk(doc, meta, k, nomor, jenis_chunk, label, bab))
            saat_ini = []

        for r in rows:
            tipe = r["unit_type"]
            if tipe == "heading_pasal":
                tutup()
                label = rapikan(str(r["text_normalized"])).rstrip(".")
                marker = _s(r["bab_marker"])
                if marker and not (bab and bab.startswith(marker)):
                    bab = marker      # BAB berganti tanpa heading_bab; jangan timpa judul yang sudah dikumpulkan
                jenis_chunk = "pasal"
                judul_bab_sisa = 0
                saat_ini = [r]
            elif tipe in ("heading_bab", "heading_paragraf"):
                tutup()
                if tipe == "heading_bab":
                    bab = _s(r["bab_marker"]) or rapikan(str(r["text_normalized"]))
                judul_bab_sisa = JUDUL_BAB_MAKS_UNIT
                label, jenis_chunk = None, "pasal"
            else:  # body
                if (judul_bab_sisa > 0 and not saat_ini
                        and int(r["indobert_token_count"]) <= JUDUL_BAB_MAKS_TOKEN
                        and not re.match(r"^\(?\d", str(r["text_normalized"]))):
                    judul_bab_sisa -= 1
                    if bab and not bab.endswith(rapikan(str(r["text_normalized"]))):
                        bab = f"{bab} {rapikan(str(r['text_normalized']))}"
                    continue
                judul_bab_sisa = 0
                saat_ini.append(r)
        tutup()
    df = pd.DataFrame(pecah_definisi(semua))
    return df


def _s(x):
    return None if x is None or (isinstance(x, float) and pd.isna(x)) else str(x)


def bangun_chunk(base: Path = RAW, max_token: int = MAX_TOKEN) -> pd.DataFrame:
    u = pd.read_csv(base / "units.csv")
    return chunk_dari_unit(u, muat_judul(base), max_token)


def judul_pendek(judul: str, maks: int = 140) -> str:
    """Judul untuk konteks indeks: judul penuh bisa ratusan huruf dan mendominasi embedding."""
    return judul if len(judul) <= maks else judul[:maks].rsplit(" ", 1)[0] + " ..."


def teks_untuk_indeks(c) -> str:
    """Teks yang dimasukkan ke embedding dan BM25: konteks dokumen + isi Pasal.
    Label Pasal ditambahkan kalau belum ada di teks (chunk lanjutan dari Pasal panjang)."""
    awal = [judul_pendek(c["judul"])]
    if c.get("bab"):
        awal.append(str(c["bab"]))
    teks = c["teks"]
    if c.get("pasal") and not teks.startswith(str(c["pasal"])):
        teks = f"{c['pasal']} (lanjutan). {teks}"
    return ". ".join(awal) + ". " + teks


if __name__ == "__main__":
    df = bangun_chunk()
    out = ROOT / "data" / "processed" / "chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(out, orient="records", lines=True, force_ascii=False)
    print(f"{len(df)} chunk dari {df['dokumen'].nunique()} dokumen -> {out}")
    print("layak diindeks:", int(df["layak_indeks"].sum()))
    print(df["jenis_chunk"].value_counts().to_string())
    print(df.loc[df["layak_indeks"], "n_token"].describe(percentiles=[.1, .5, .9, .99]).round(1).to_string())
