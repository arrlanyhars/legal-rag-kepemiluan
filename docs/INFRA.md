# Infrastruktur

## Susunannya

```mermaid
flowchart LR
  L[Laptop: kode, data, evaluasi] -- git push --> G[GitHub: kode dan hasil evaluasi]
  L -- rsync dan scp --> V
  U[Pengguna] -- HTTPS --> N
  subgraph V[VPS Ubuntu 24.04]
    N[nginx] --> A[FastAPI, port 8000 hanya lokal]
    A --> D[(chunks.jsonl dan vektor di memori)]
    A --> M[model e5 dan reranker]
  end
  A -. hanya kalau API key diisi .-> X[API LLM]
```

| Bagian | Isi |
|---|---|
| Server | Ubuntu 24.04, 2 vCPU, 4 GB RAM. Aplikasi memakai sekitar 1,5 GB |
| Aplikasi | FastAPI, dijalankan sebagai layanan systemd (`deploy/legal-rag.service`) |
| Akses | domain diarahkan ke IP server, nginx meneruskan ke aplikasi, sertifikat Let's Encrypt diperpanjang otomatis |
| Mode LLM | menyala di server demo. Tanpa key, jawaban berupa kutipan langsung |

## Penyimpanan data

Tidak ada server database. Data dibaca dari berkas ke memori saat aplikasi mulai.

| Berkas | Isi |
|---|---|
| `data/processed/chunks.jsonl` | teks tiap Pasal, judul peraturan, halaman, baris |
| `data/processed/emb_*.npy` | 20.647 vektor, 768 angka per vektor |
| `data/tambahan/` | peraturan yang ditambahkan belakangan, punya berkas vektor sendiri |
| `logs/permintaan.jsonl` | catatan tiap permintaan |

Untuk sekitar 20 ribu vektor, membandingkan satu per satu masih cepat. Kalau datanya jauh lebih besar atau sering berubah,
perlu vector database (misalnya Qdrant atau pgvector).

## Menambah peraturan

```bash
python scripts/tambah_peraturan.py peraturan.txt --jenis "Peraturan KPU" --nomor 3 --tahun 2026 --tentang "Kampanye pemilihan umum"
python scripts/tambah_peraturan.py --daftar
python scripts/tambah_peraturan.py --hapus "Peraturan KPU Nomor 3 Tahun 2026"
```

Setelah itu aplikasi dinyalakan ulang. Model tidak perlu dilatih lagi, dan data utama tidak dihitung ulang. Di server,
salin folder `data/tambahan/` lalu jalankan `sudo systemctl restart legal-rag`.

Batasannya:
- Masukan harus teks dengan baris `BAB` dan `Pasal` sendiri. PDF hasil pindaian belum bisa.
- Peraturan lama yang sudah diganti tetap ikut muncul, karena tidak ada data status berlaku.
- Angka evaluasi diukur tanpa data tambahan. Kalau datanya banyak bertambah, evaluasi dan ambang perlu dicek lagi.

## Tag topik

Tiap sumber diberi tag dari kata di judul peraturannya (`src/tag.py`), misalnya pencalonan, kampanye, data pemilih,
pengawasan, sengketa dan pelanggaran, atau kode etik. Tag hanya keterangan dan tidak dipakai untuk menyaring.
Judul yang tidak cocok dengan aturan mana pun diberi tag "umum", dan aturannya belum dicek manual satu per satu.
