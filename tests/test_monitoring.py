import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("mon", Path(__file__).resolve().parents[1] / "scripts" / "laporan_monitoring.py")
mon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mon)


def log(n=100, fallback=0.1, lat=300, galat=0):
    baris = [{"status": "ok", "fallback": i < n * fallback, "keyakinan": 6.0 if i >= n * fallback else 1.0,
              "latency_ms": lat + i} for i in range(n - galat)]
    baris += [{"status": "error"} for _ in range(galat)]
    return pd.DataFrame(baris)


def test_kondisi_sehat_tidak_memicu_alarm():
    assert mon.ringkas(log(), baseline_keyakinan=6.0)["alarm"] == []


def test_fallback_rate_tinggi_memicu_alarm():
    assert any("fallback" in a for a in mon.ringkas(log(fallback=0.6))["alarm"])


def test_latency_p95_tinggi_memicu_alarm():
    assert any("p95" in a for a in mon.ringkas(log(lat=2500))["alarm"])


def test_error_rate_tinggi_memicu_alarm():
    assert any("error rate" in a for a in mon.ringkas(log(galat=5))["alarm"])


def test_keyakinan_turun_jauh_dari_baseline_memicu_alarm():
    assert any("keyakinan" in a for a in mon.ringkas(log(), baseline_keyakinan=12.0)["alarm"])


def test_umpan_balik_negatif_memicu_alarm_hanya_jika_cukup_banyak():
    df = log()
    sedikit = pd.concat([df, pd.DataFrame([{"status": "umpan_balik", "benar": False}] * 3)])
    banyak = pd.concat([df, pd.DataFrame([{"status": "umpan_balik", "benar": False}] * 12)])
    assert not any("umpan balik" in a for a in mon.ringkas(sedikit)["alarm"])
    assert any("umpan balik" in a for a in mon.ringkas(banyak)["alarm"])


def test_log_kosong_dilaporkan_bukan_crash():
    assert mon.ringkas(pd.DataFrame())["alarm"]
