#!/usr/bin/env python3
"""Simulasi jual beli saham per emiten (BAB III 3.10.5, versi emiten). Tidak melatih ulang model, cukup CPU, kurang dari 1 menit.

    cd ~/project/penelitian_affan
    python backtest_emiten.py --base . --mode FULL

Aturan sama dengan p13_backtest.py (T34), hanya asetnya saham emiten itu sendiri, bukan IHSG:
  - long/flat (tanpa short selling): pegang saham pada hari bursa berikutnya bila ramalan return kumulatif
    emiten t+1..t+H > 0, selain itu kas;
  - biaya 0,15% beli dan 0,25% jual (termasuk pajak jual);
  - uji Sharpe Jobson-Korkie dengan koreksi Memmel terhadap beli-lalu-tahan saham yang sama.
Sinyal dari 4 pendekatan (TopDown, TopDown-Rezim, Individual, Global); pendekatan terbaik per emiten
diambil dari Theil U2 rata-rata di T24 (sama dengan tabel pendekatan terbaik per emiten).

Menulis ke <base>/results_<mode>/tables/:
  T34b_backtest_emiten.csv          semua emiten x pendekatan x horizon sinyal + beli-lalu-tahan
  T34c_backtest_emiten_ringkas.csv  satu baris per emiten: pendekatan terbaik, sinyal terbaik, dibanding beli-lalu-tahan
  T34d_kurva_emiten.csv             kurva nilai investasi (awal = 1) untuk dashboard
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=".")
ap.add_argument("--mode", default="FULL")
a = ap.parse_args()
BASE = Path(a.base).expanduser().resolve()
RES = BASE / f"results_{a.mode.lower()}"
TAB = RES / "tables"

HORIZONS = [1, 5, 22, 65, 130, 260]
EMITEN = ["BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "DSSA", "BYAN", "BREN", "UNVR", "ICBP", "ANTM", "AMMN", "UNTR"]
APPROACH = ["TopDown", "TopDown-Rezim", "Individual", "Global"]
COST_BUY, COST_SELL = 0.0015, 0.0025

ds = pd.read_csv(BASE / "preprocessed" / "dataset_preprocessed.csv", index_col=0, parse_dates=True)
dates = ds.index
td = ds["is_trading_day"].values.astype(bool)
tdi = np.where(td)[0]


def next_trading_return(origins):
    nxt = np.full(len(origins), -1)
    j = np.searchsorted(tdi, origins + 1)
    ok = j < len(tdi)
    nxt[ok] = tdi[j[ok]]
    return nxt


def backtest(z, H, y):
    """Sama persis dengan backtest() di p13_backtest.py, dengan y = log-return emiten."""
    o = z["origins"].astype(int); keep = td[o]
    o = o[keep]
    idx = o[:, None] + 1 + np.arange(H)[None, :]
    tdm = np.where(idx < len(td), td[np.minimum(idx, len(td) - 1)], True)
    Ch = (z["P"][keep, :H] * tdm).sum(1)
    j = next_trading_return(o); ok = j >= 0
    o, Ch, j = o[ok], Ch[ok], j[ok]
    r = np.nan_to_num(y[j]); pos = (Ch > 0).astype(float)
    dpos = np.diff(np.r_[0.0, pos])
    cost = np.where(dpos > 0, COST_BUY, 0) + np.where(dpos < 0, COST_SELL, 0)
    strat = pos * r - cost
    return pd.Series(strat, index=dates[j]), pd.Series(r, index=dates[j]), pos


def perf(s):
    eq = np.exp(s.cumsum()); dd = eq / eq.cummax() - 1
    ann = s.mean() * 252; vol = s.std() * np.sqrt(252)
    return {"Return kumulatif (%)": (eq.iloc[-1] - 1) * 100, "Return tahunan (%)": ann * 100, "Vol tahunan (%)": vol * 100,
            "Sharpe": ann / vol if vol > 0 else np.nan, "MDD (%)": dd.min() * 100}


def jk_memmel(a, b):
    a, b = np.asarray(a), np.asarray(b); n = len(a)
    ma, mb, sa, sb = a.mean(), b.mean(), a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan, np.nan
    rho = np.corrcoef(a, b)[0, 1]
    th = (2 - 2 * rho + 0.5 * (ma / sa) ** 2 + 0.5 * (mb / sb) ** 2 - (ma * mb / (sa * sb)) * rho ** 2) / n
    zst = (ma / sa - mb / sb) / np.sqrt(th)
    return zst, 2 * stats.norm.sf(abs(zst))


# pendekatan terbaik per emiten = Theil U2 rata-rata 6 horizon terkecil di T24 (data uji)
t24 = pd.read_csv(TAB / "T24_emiten_pendekatan_holdout.csv")
best = (t24[t24.pendekatan.isin(APPROACH)].groupby(["emiten", "pendekatan"]).TheilU2.mean()
        .reset_index().sort_values("TheilU2").drop_duplicates("emiten").set_index("emiten").pendekatan.to_dict())

rows, kurva, hilang = [], [], []
for split in ["val", "holdout"]:
    for e in EMITEN:
        y = ds[f"lr_{e}"].values
        bh = None
        for m in APPROACH:
            f = RES / "pred" / f"{m}__{e}__{split}.npz"
            if not f.exists():
                if split == "holdout":
                    hilang.append(f.name)
                continue
            z = np.load(f, allow_pickle=True)
            for H in HORIZONS:
                s, bh_, pos = backtest(z, H, y)
                if bh is None or len(bh_) > len(bh):
                    bh = bh_
                jk, pjk = jk_memmel(s.values, bh_.values)
                rows.append({"split": split, "emiten": e, "pendekatan": m, "terbaik": m == best.get(e), "H": H, **perf(s),
                             "Eksposur (%)": pos.mean() * 100, "Transaksi": int(np.abs(np.diff(np.r_[0, pos])).sum()),
                             "Hit rate (%)": np.mean((pos > 0) == (bh_.values > 0)) * 100, "JK-Memmel z": jk, "p Sharpe ≠ B&H": pjk})
                if split == "holdout" and m == best.get(e):
                    kurva.append(pd.DataFrame({"tanggal": s.index, "emiten": e, "seri": f"Sinyal H+{H}", "nilai": np.exp(s.cumsum()).values}))
        if bh is not None:
            rows.append({"split": split, "emiten": e, "pendekatan": "Buy&Hold", "terbaik": False, "H": 0, **perf(bh), "Eksposur (%)": 100.0})
            if split == "holdout":
                kurva.append(pd.DataFrame({"tanggal": bh.index, "emiten": e, "seri": "Beli lalu tahan", "nilai": np.exp(bh.cumsum()).values}))

bt = pd.DataFrame(rows)
if bt.empty:
    raise SystemExit("Tidak ada file prediksi emiten di " + str(RES / "pred"))
bt.round(4).to_csv(TAB / "T34b_backtest_emiten.csv", index=False)

ring = []
for (split, e), g in bt.groupby(["split", "emiten"], sort=False):
    b = g[g.pendekatan == "Buy&Hold"].iloc[0]
    x = g[g.terbaik].sort_values("Sharpe", ascending=False)
    if x.empty:
        continue
    t = x.iloc[0]
    ring.append({"split": split, "emiten": e, "pendekatan terbaik": t.pendekatan, "sinyal terbaik (H)": int(t.H),
                 "Return strategi (%)": t["Return kumulatif (%)"], "Return beli-tahan (%)": b["Return kumulatif (%)"],
                 "Sharpe strategi": t.Sharpe, "Sharpe beli-tahan": b.Sharpe, "MDD strategi (%)": t["MDD (%)"], "MDD beli-tahan (%)": b["MDD (%)"],
                 "Transaksi": t.Transaksi, "p Sharpe ≠ B&H": t["p Sharpe ≠ B&H"],
                 "Sinyal signifikan (dari 6)": int((g[g.terbaik]["p Sharpe ≠ B&H"] < .05).sum())})
rg = pd.DataFrame(ring)
rg.round(4).to_csv(TAB / "T34c_backtest_emiten_ringkas.csv", index=False)
if kurva:
    pd.concat(kurva).round({"nilai": 5}).to_csv(TAB / "T34d_kurva_emiten.csv", index=False)

if hilang:
    print(f"file prediksi tidak ditemukan ({len(hilang)}), contoh: {hilang[:3]}")
for split in ["val", "holdout"]:
    r = rg[rg.split == split]
    if r.empty:
        continue
    print(f"\n[{split}] pendekatan terbaik per emiten, sinyal dengan Sharpe tertinggi:")
    print(r.drop(columns="split").round(3).to_string(index=False))
    n = len(bt[(bt.split == split) & (bt.pendekatan != "Buy&Hold")])
    s = (bt[(bt.split == split) & (bt.pendekatan != "Buy&Hold")]["p Sharpe ≠ B&H"] < .05).sum()
    print(f"[{split}] kombinasi emiten x pendekatan x sinyal yang Sharpe-nya signifikan beda dari beli-lalu-tahan: {s} dari {n}")
print("\nSELESAI:", TAB / "T34b_backtest_emiten.csv", "|", TAB / "T34c_backtest_emiten_ringkas.csv", "|", TAB / "T34d_kurva_emiten.csv")
