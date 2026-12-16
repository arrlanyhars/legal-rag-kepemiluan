#!/usr/bin/env python3
"""Ringkasan pemantauan dari logs/permintaan.jsonl, dengan aturan alarm sederhana.

    python scripts/laporan_monitoring.py [path_log]

Aturan alarm (dapat diubah di ATURAN):
  error rate        > 1%       sistem gagal memproses
  p95 latency       > 2000 ms  terlalu lambat untuk dipakai interaktif
  fallback rate     > 35%      banyak pertanyaan tidak terjawab: cakupan data kurang atau pertanyaan bergeser
  umpan balik       > 30% 'tidak membantu' (minimal 10 umpan balik)
  keyakinan median  turun > 25% dari baseline dev: pola pertanyaan atau data berubah
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd

ATURAN = {"error_rate": 0.01, "p95_ms": 2000, "fallback_rate": 0.35, "tidak_membantu": 0.30, "turun_keyakinan": 0.25}


def baca(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()])


def ringkas(df: pd.DataFrame, baseline_keyakinan: float | None = None) -> dict:
    if df.empty:
        return {"permintaan": 0, "alarm": ["tidak ada data log"]}
    perm = df[df["status"].isin(["ok", "error"])]
    ok = perm[perm["status"] == "ok"].copy()
    fb = df[df["status"] == "umpan_balik"].copy()
    if len(ok):
        ok["fallback"] = ok["fallback"].astype(bool)      # kolom campur NaN terbaca object; ~ pada bool object salah
    if len(fb):
        fb["benar"] = fb["benar"].astype(bool)
    r = {"permintaan": len(perm), "error_rate": round(float((perm["status"] == "error").mean()), 4)}
    if len(ok):
        r["fallback_rate"] = round(float(ok["fallback"].mean()), 4)
        r["latency_p50_ms"] = round(float(np.percentile(ok["latency_ms"], 50)), 1)
        r["latency_p95_ms"] = round(float(np.percentile(ok["latency_ms"], 95)), 1)
        r["keyakinan_median"] = round(float(ok.loc[~ok["fallback"], "keyakinan"].median()), 3) if (~ok["fallback"]).any() else None
        if "llm_ditolak" in ok:
            r["llm_dibuang_rate"] = round(float(ok["llm_ditolak"].fillna(False).mean()), 4)
    if len(fb) >= 1:
        r["umpan_balik"] = {"jumlah": len(fb), "tidak_membantu": round(float((~fb["benar"]).mean()), 3)}
    alarm = []
    if r["error_rate"] > ATURAN["error_rate"]:
        alarm.append(f"error rate {r['error_rate']:.1%} > {ATURAN['error_rate']:.0%}")
    if r.get("latency_p95_ms", 0) > ATURAN["p95_ms"]:
        alarm.append(f"p95 latency {r['latency_p95_ms']} ms > {ATURAN['p95_ms']}")
    if r.get("fallback_rate", 0) > ATURAN["fallback_rate"]:
        alarm.append(f"fallback rate {r['fallback_rate']:.0%} > {ATURAN['fallback_rate']:.0%}")
    ub = r.get("umpan_balik")
    if ub and ub["jumlah"] >= 10 and ub["tidak_membantu"] > ATURAN["tidak_membantu"]:
        alarm.append(f"{ub['tidak_membantu']:.0%} umpan balik 'tidak membantu'")
    if baseline_keyakinan and r.get("keyakinan_median") is not None \
            and r["keyakinan_median"] < baseline_keyakinan * (1 - ATURAN["turun_keyakinan"]):
        alarm.append(f"keyakinan median {r['keyakinan_median']} turun jauh dari baseline {baseline_keyakinan}")
    r["alarm"] = alarm
    return r


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "logs" / "permintaan.jsonl"
    base = None
    det = ROOT / "reports" / "pipeline_dev_ekstraktif_detail.csv"
    if det.exists():
        d = pd.read_csv(det)
        base = round(float(d.loc[d["dapat_dijawab"] & ~d["fallback"], "keyakinan"].median()), 3)
    r = ringkas(baca(path), base)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    (ROOT / "reports" / "monitoring.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if r["alarm"] else 0


if __name__ == "__main__":
    sys.exit(main())
