#!/usr/bin/env bash
# Dijalankan di server (Ubuntu), dari folder proyek:  bash deploy/setup.sh
set -euo pipefail

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
# torch versi CPU saja, versi biasa di Linux menarik paket GPU yang besar
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt

# data/processed/ (embedding dan chunks.jsonl) harus sudah disalin dari laptop
test -f data/processed/chunks.jsonl || { echo "data/processed/chunks.jsonl belum ada, salin dulu dari laptop"; exit 1; }

# layanan otomatis: jalan lagi kalau server restart
sed "s#__DIR__#$PWD#g; s#__USER__#$USER#g" deploy/legal-rag.service | sudo tee /etc/systemd/system/legal-rag.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now legal-rag
echo "selesai. Cek: sudo systemctl status legal-rag"
