"""API dan antarmuka web untuk Asisten Regulasi Kepemiluan.

Jalankan:  uvicorn src.api:app --port 8000     lalu buka http://localhost:8000

Setiap permintaan dicatat ke logs/permintaan.jsonl (waktu, id, panjang pertanyaan,
fallback, keyakinan, latency, sumber teratas) untuk pemantauan. Teks pertanyaan
ikut dicatat; untuk penggunaan nyata ini perlu persetujuan pengguna dan retensi.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.rag import DISCLAIMER, Konfigurasi, RAG

ROOT = Path(__file__).resolve().parents[1]
LOG = Path(os.environ.get("RAG_LOG", ROOT / "logs" / "permintaan.jsonl"))
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MAKS_PANJANG = 500


class Tanya(BaseModel):
    pertanyaan: str = Field(..., max_length=MAKS_PANJANG)
    mode: str = Field("ekstraktif", pattern="^(ekstraktif|llm)$")


class UmpanBalik(BaseModel):
    id: str
    benar: bool
    komentar: str = Field("", max_length=500)


def _bangun_rag() -> RAG:
    from src.retrieval import Retriever
    ambang = json.loads((ROOT / "reports" / "ambang.json").read_text())["ambang"]
    rag = RAG(Retriever(tambahan=True), Konfigurasi(reranker=RERANKER, ambang=ambang, top_k=3))
    from src.generator import buat_generator
    rag.generator = buat_generator()
    rag.jawab("pemanasan sistem")
    return rag


def _catat(entri: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entri, ensure_ascii=False) + "\n")


def buat_app(rag_factory=_bangun_rag) -> FastAPI:
    state = {}

    @asynccontextmanager
    async def lifespan(app):
        state["rag"] = rag_factory()
        yield

    app = FastAPI(title="Asisten Regulasi Kepemiluan", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "siap": "rag" in state}

    @app.get("/info")
    def info():
        gen = getattr(state.get("rag"), "generator", None)
        return {"llm": gen is not None, "model": getattr(gen, "nama", None)}

    @app.post("/tanya")
    def tanya(req: Tanya):
        if not req.pertanyaan.strip():
            raise HTTPException(status_code=422, detail="pertanyaan tidak boleh kosong")
        rid = uuid.uuid4().hex[:10]
        t0 = time.perf_counter()
        try:
            h = state["rag"].jawab(req.pertanyaan, mode=req.mode)
        except Exception as e:                       # galat tidak boleh membuat server mati
            _catat({"waktu": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": rid, "status": "error", "galat": str(e)[:200]})
            raise HTTPException(status_code=500, detail="terjadi kesalahan saat memproses pertanyaan")
        ms = (time.perf_counter() - t0) * 1000
        _catat({"waktu": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": rid, "status": "ok", "mode": req.mode,
                "panjang": len(req.pertanyaan), "fallback": h.fallback, "keyakinan": round(h.keyakinan, 3),
                "latency_ms": round(ms, 1), "sumber_teratas": h.sumber[0]["chunk_id"] if h.sumber else None,
                "llm_ditolak": bool(getattr(h, "ditolak_llm", "")), "llm_alasan": getattr(h, "ditolak_llm", "")})
        return {"id": rid, "jawaban": h.jawaban, "fallback": h.fallback, "keyakinan": round(h.keyakinan, 3),
                "sumber": [{k: v for k, v in s.items() if k != "dokumen"} for s in h.sumber],
                "latency_ms": {k: round(v, 1) for k, v in h.latency_ms.items()}, "peringatan": DISCLAIMER, "mode": h.mode, "catatan_llm": h.ditolak_llm}

    @app.post("/umpan-balik")
    def umpan_balik(u: UmpanBalik):
        _catat({"waktu": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": u.id, "status": "umpan_balik",
                "benar": u.benar, "komentar": u.komentar})
        return {"tercatat": True}

    @app.get("/")
    def beranda():
        return FileResponse(ROOT / "web" / "index.html")

    return app


app = buat_app()
