#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''Versi skrip dari skripsi_fusion.ipynb (isi identik) untuk dijalankan di background:

    bash jalankan.sh FULL            # atau: nohup python -u run_skripsi.py --mode FULL > log.txt 2>&1 &

Semua hasil berat (HMM, embedding teks, ARIMA, RNN, TFT, tuning) disimpan ke disk dan dilewati bila sudah ada,
jadi skrip aman dijalankan ulang setelah terhenti. Setelah selesai, buka notebook lalu Run All: hasil dimuat dari cache.
'''
import argparse, os, sys, time
_ap = argparse.ArgumentParser()
_ap.add_argument("--mode", default=os.environ.get("SKRIPSI_MODE", "FULL"), choices=["FULL", "QUICK", "SMOKE"])
_ap.add_argument("--base", default=os.environ.get("SKRIPSI_BASE", "/root/news"))
_args = _ap.parse_args()
os.environ["SKRIPSI_MODE"], os.environ["SKRIPSI_BASE"] = _args.mode, _args.base
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.show = lambda *a, **k: plt.close("all")          # tanpa layar: simpan gambar lalu tutup agar memori tidak menumpuk
_T0 = time.time()
def _log(msg):
    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')} | +{(time.time() - _T0) / 60:.1f} mnt] ===== {msg} =====", flush=True)
_log(f"MULAI run_skripsi.py | mode {_args.mode} | base {_args.base}")
_log('Prediksi Multi-Horizon IHSG dengan Temporal Fusion Transformer Multimodal')
# %% [markdown]
# # Prediksi Multi-Horizon IHSG dengan Temporal Fusion Transformer Multimodal
# **Strategi fusion:** Early · Intermediate · Late · Cross-Modal Attention · Weighted
#
# Notebook ini menjalankan seluruh alur: EDA → preprocessing → rezim pasar **per horizon** →
# baseline → TFT dengan 5 strategi fusion → studi ablasi → varian encoder-decoder → pemodelan per emiten
# (top-down dari IHSG vs model individual vs model global) → rangkaian uji statistik → interpretabilitas → backtesting.
#
# **Mode eksekusi** (atur lewat variabel lingkungan `SKRIPSI_MODE` atau langsung di sel di bawah):
# * `FULL`  – konfigurasi sesuai BAB III (10 fold, ruang pencarian Tabel 3.9, 50 trial Optuna & BO, grid fusion × varian RNN) untuk GPU.
# * `QUICK` – konfigurasi ringan agar seluruh notebook selesai di CPU (5 fold genap, hidden 16, epoch dibatasi, tuning mini).
# * `SMOKE` – konfigurasi sangat kecil hanya untuk memastikan seluruh sel berjalan tanpa error (angkanya bukan hasil penelitian).
#
# Seluruh hasil disimpan ke disk; sel pelatihan melewati model yang file hasilnya sudah ada, sehingga notebook bisa dilanjutkan.
#
# **Dependensi:** `pip install torch pandas numpy scipy scikit-learn statsmodels arch hmmlearn optuna scikit-optimize seaborn pyarrow sentence-transformers`
#
# **Struktur folder `BASE`:** `data/close_domestik.csv`, `data/close_makro.csv`, `data/dataset_gabungan.csv`; opsional
# `sentimen/skor_entitas.parquet` + `merged/berita_gabungan.parquet` (skor per artikel & teks penuh) atau `berita/*.json` (format n8n).
# Untuk mengulang model tertentu, hapus file `results_<mode>/pred/<model>__*.npz`; untuk mengulang embedding teks, hapus
# `preprocessed/text_emb_daily.npz`.

# %%
import os, json, time, math, warnings, itertools, logging, pickle, gc
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # kurangi fragmentasi memori GPU (anti-OOM)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from statsmodels.tsa.stattools import adfuller
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*Sorting by default.*")
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")
try:
    display
except NameError:                                   # dijalankan sebagai skrip
    def display(x): print(x.to_string() if hasattr(x, "to_string") else x)

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # indeks GPU = urutan nvidia-smi (default CUDA: tercepat dulu)
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
MODE = os.environ.get("SKRIPSI_MODE", "FULL").upper()    # "FULL" (GPU) | "QUICK" (CPU) | "SMOKE" (uji jalan)

# ================= PATH =================
BASE     = Path(os.environ.get("SKRIPSI_BASE", "/root/news"))
DATA_DIR = BASE / "data"                          # close_domestik.csv, close_makro.csv, dataset_gabungan.csv
DATA     = DATA_DIR / "dataset_gabungan.csv"
FIG      = BASE / "eda";              FIG.mkdir(parents=True, exist_ok=True)
OUT      = BASE / "preprocessed";     OUT.mkdir(parents=True, exist_ok=True)
RES      = BASE / f"results_{MODE.lower()}"; RES.mkdir(parents=True, exist_ok=True)
FIGR     = RES / "figures";           FIGR.mkdir(parents=True, exist_ok=True)
TAB      = RES / "tables";            TAB.mkdir(parents=True, exist_ok=True)

# ================= PERIODE (BAB III) =================
START, END    = "2015-01-01", os.environ.get("SKRIPSI_END", "2026-10-23")   # akhir data (holdout s.d. tanggal ini)
TUNE_END      = "2024-12-31"
HOLDOUT_START = "2025-01-01"
HORIZONS = [1, 5, 22, 65, 130, 260]               # Tabel 3.13
H_MAX = max(HORIZONS)
H_NAME = {1: "Daily", 5: "Weekly", 22: "Monthly", 65: "Quarterly", 130: "Semi-Annual", 260: "Annual"}

# ================= KELOMPOK VARIABEL =================
SEKTOR = {
    "Indeks":              ["IHSG"],
    "Perbankan":           ["BBCA", "BBRI", "BMRI", "BBNI"],
    "Telekomunikasi":      ["TLKM"],
    "Otomotif & Industri": ["ASII"],
    "Energi":              ["DSSA", "BYAN"],
    "Energi Terbarukan":   ["BREN"],
    "Konsumer":            ["UNVR", "ICBP"],
    "Pertambangan":        ["ANTM", "AMMN"],
    "Alat Berat":          ["UNTR"],
}
MAKRO = {
    "Komoditas":              ["WTI_OIL", "GOLD"],
    "Nilai Tukar & Dolar AS": ["USD_IDR", "DXY"],
    "Suku Bunga AS":          ["US10Y"],
    "Volatilitas Pasar":      ["VIX"],
}
SENT_GROUP = {**{g: e for g, e in SEKTOR.items() if g != "Indeks"},
              "Pasar": ["MARKET"],
              **{f"Makro: {g}": e for g, e in MAKRO.items()}}
PRICE_COLS = sum(SEKTOR.values(), [])
MACRO_COLS = sum(MAKRO.values(), [])
GROUP_OF   = {c: g for g, cs in {**SEKTOR, **MAKRO}.items() for c in cs}
EMITEN   = [c for c in PRICE_COLS if c != "IHSG"]
MACRO    = MACRO_COLS
DOM      = PRICE_COLS
IPO      = ["BREN", "AMMN"]
SENT_ENT = EMITEN + MACRO + ["MARKET"]

# ================= KONFIGURASI EKSPERIMEN =================
# FULL  : sesuai BAB III (GPU).  QUICK: versi ringan untuk CPU.  SMOKE: sangat kecil, hanya untuk memastikan semua sel jalan
# (angka hasil SMOKE TIDAK untuk dilaporkan).
CFG_ALL = {
    "FULL":  dict(folds=list(range(1, 11)), variant_folds=list(range(1, 11)),
                  tft=dict(hidden=32, heads=2, dropout=0.2, lr=1e-3, batch=64, L=60, clip=0.1, layers=2),
                  max_epochs=50, patience=5, train_stride=1, hmm_starts=20,
                  rnn_lookbacks=[30, 60, 90], rnn_epochs=100, rnn_patience=10,
                  tune_trials=50, tune_folds=list(range(1, 11)), tune_epochs=50, tune_variants="all",
                  emiten=None, global_stride=1),
    "QUICK": dict(folds=[2, 4, 6, 8, 10], variant_folds=[8, 10],      # fold genap -> validasi tidak tumpang tindih
                  tft=dict(hidden=16, heads=2, dropout=0.2, lr=1e-3, batch=64, L=60, clip=0.5, layers=1),
                  max_epochs=10, patience=2, train_stride=2, hmm_starts=4,
                  rnn_lookbacks=[60], rnn_epochs=40, rnn_patience=6,
                  tune_trials=6, tune_folds=[6, 10], tune_epochs=6, tune_variants=["TFT-LSTM"],
                  emiten=None, global_stride=4),
    "SMOKE": dict(folds=[8, 10], variant_folds=[10],
                  tft=dict(hidden=8, heads=2, dropout=0.2, lr=1e-3, batch=128, L=30, clip=0.5, layers=1),
                  max_epochs=1, patience=1, train_stride=8, hmm_starts=2,
                  rnn_lookbacks=[30], rnn_epochs=1, rnn_patience=1,
                  tune_trials=2, tune_folds=[10], tune_epochs=1, tune_variants=["TFT-LSTM"],
                  emiten=["BBCA", "TLKM", "BREN"], global_stride=16),
}
# ================= PILIHAN METODE (default = rekomendasi; nilai lain = versi lama / alternatif) =================
SCALERS     = ["robust", "standard"]   # Tabel 3.5: keduanya dibandingkan; "robust" = skema utama semua eksperimen
MAIN_SCALER = "robust"
CLIP        = None        # None = nilai ekstrem dipertahankan apa adanya (BAB III 3.4.2); angka (mis. 10) = batasi |x| setelah scaling
REGIME_FEAT = "onehot"    # "onehot" = dummy rezim (BAB III 3.6) | "prob" = probabilitas forward-filter | "both"
HMM_INPUT   = "vix+ret"   # H+1 selalu log-VIX univariat; H>=5: "vix+ret" (log-VIX + return IHSG) | "vix" (log-VIX saja)
TECH_FORM   = "stationary"  # "stationary" (rasio thd harga) | "level" (SMA/EMA/BB level seperti versi lama) | "both"
# True = tiap strategi fusion (IF/LF/CMA/WF) di-tuning sendiri pada keempat varian encoder dengan Optuna dan BO,
# jumlah trial setara tuning EF. Aktifkan dengan env SKRIPSI_TUNE_FUSIONS=1;
# pilihan ini diingat lewat file penanda di folder hasil sehingga run notebook berikutnya ikut memuat model *_tuned.
TUNE_FUSIONS = os.environ.get("SKRIPSI_TUNE_FUSIONS", "0") == "1"   # 0 = tidak ada tuning per fusion
CMA_QUERY = "Teks"   # Cross-Modal Attention: modalitas Teks sebagai query (Q); modalitas lain sebagai key/value (K, V)
# Protokol tuning per fusion (IF/LF/CMA/WF) untuk keempat varian: FU_TRIALS trial Optuna, objektif = rata-rata RMSE fold FU_FOLDS.
# Varian yang sudah punya >= FU_TRIALS trial 10-fold dipilih ulang dari log dengan aturan yang sama (rata-rata fold FU_FOLDS).
VSHORT = {"TFT-LSTM": "LSTM", "TFT-BiLSTM": "BiLSTM", "TFT-GRU": "GRU", "TFT-BiGRU": "BiGRU"}   # varian encoder-decoder
# Varian yang ikut model utama (tuning per fusion, training, analisis). Contoh hanya LSTM: SKRIPSI_VARIANTS=LSTM
_VR = [x.strip() for x in os.environ.get("SKRIPSI_VARIANTS", "LSTM,BiLSTM,GRU,BiGRU").split(",") if x.strip()]
VSHORT = {k: v for k, v in VSHORT.items() if v in _VR}
TUNE_FUSION_TRIALS = None   # None = sama dengan jumlah trial tuning EF (CFG['tune_trials'])

# ================= MODALITAS TEKS (full_text) =================
TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"   # bisa diganti, mis. intfloat/multilingual-e5-base
TEXT_DIM_SRC, TEXT_DIM_ENT = 32, 8          # dimensi PCA embedding per sumber dan per entitas
TEXT_MAX_CHUNKS, TEXT_CHUNK_WORDS = 4, 200  # full_text dipotong per ~200 kata, maksimal 4 potongan per artikel
CFG = CFG_ALL[MODE]
FU_TRIALS = 10 if MODE == "FULL" else CFG["tune_trials"]
FU_FOLDS = CFG["tune_folds"][-3:]
SEED = 42
np.random.seed(SEED)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.titlesize": 11})
_HELPER = os.environ.get("SKRIPSI_STOP_AFTER_TRAIN") == "1"     # proses pembantu: tidak menulis tabel/gambar
def save(fig, name, folder=None):
    if _HELPER:
        return
    fig.savefig((folder or FIG) / f"{name}.png", bbox_inches="tight")

import re as _re
_VF = _re.compile(r"^TFT-(LSTM|BiLSTM|GRU|BiGRU)-(EF|IF|LF|CMA|WF)(_std)?$")
def savetab(df, name, index=True):
    """Simpan tabel; bila ada kolom `model` berformat TFT-{varian}-{fusion}, ditambah kolom `varian` dan `fusion`."""
    if isinstance(df, pd.DataFrame) and "model" in df.columns and "varian" not in df.columns:
        mt = df["model"].astype(str).map(lambda s: _VF.match(s))
        if mt.map(bool).any():
            df = df.copy(); i = list(df.columns).index("model") + 1
            df.insert(i, "fusion", mt.map(lambda m: m.group(2) if m else ""))
            df.insert(i, "varian", mt.map(lambda m: f"TFT-{m.group(1)}" if m else ""))
    if not _HELPER:
        df.to_csv(TAB / f"{name}.csv", index=index)
    return df

print(f"MODE = {MODE} | BASE = {BASE} | hasil -> {RES}")


_log('1. Exploratory Data Analysis')
# %% [markdown]
# ## 1. Exploratory Data Analysis

# %%
df = pd.read_csv(DATA, parse_dates=["Date"]).set_index("Date").sort_index()
df = df.dropna(subset=MACRO_COLS)
print(f"Data EDA: {df.shape[0]:,} hari bursa × {df.shape[1]} kolom | {df.index.min().date()} s.d. {df.index.max().date()}")

_log('Gambaran umum dan nilai kosong')
# %% [markdown]
# ### Gambaran umum dan nilai kosong

# %%
ov = pd.DataFrame({
    "Kelompok":     [GROUP_OF[c] for c in PRICE_COLS + MACRO_COLS],
    "Mulai data":   [df[c].first_valid_index().date() for c in PRICE_COLS + MACRO_COLS],
    "Jumlah data":  [df[c].notna().sum() for c in PRICE_COLS + MACRO_COLS],
    "Kosong":       [df[c].isna().sum() for c in PRICE_COLS + MACRO_COLS],
    "Kosong (%)":   [round(df[c].isna().mean() * 100, 1) for c in PRICE_COLS + MACRO_COLS],
}, index=PRICE_COLS + MACRO_COLS)
display(ov)
print("Kolom sentimen:", sum(c.startswith("sent_") for c in df), "| kolom jumlah berita:", sum(c.startswith("n_") for c in df))

_log('Statistik deskriptif harga per kelompok')
# %% [markdown]
# ### Statistik deskriptif harga per kelompok

# %%
desc = df[PRICE_COLS + MACRO_COLS].describe().T
desc.insert(0, "Kelompok", [GROUP_OF[c] for c in desc.index])
desc["CV (%)"] = desc["std"] / desc["mean"] * 100           
display(desc.round(2))
desc.round(4).to_csv(FIG / "statistik_deskriptif_harga.csv")

_log('Pergerakan harga per sektor')
# %% [markdown]
# ### Pergerakan harga per sektor

# %%
groups = list(SEKTOR.items())
nrow = int(np.ceil(len(groups) / 2))
fig, axes = plt.subplots(nrow, 2, figsize=(14, 3.0 * nrow), sharex=True)
for ax, (g, cols) in zip(axes.flat, groups):
    for c in cols:
        s = df[c].dropna()
        ax.plot(s.index, s if g == "Indeks" else s / s.iloc[0] * 100, lw=1, label=c)
    ax.set_title(f"{g} " + ("(level)" if g == "Indeks" else "(dinormalisasi, awal = 100)"))
    ax.legend(fontsize=8, loc="upper left")
for ax in axes.flat[len(groups):]:
    ax.set_visible(False)
fig.suptitle("Pergerakan Harga Penutupan IHSG dan Emiten per Sektor", y=1.0, fontsize=13)
fig.tight_layout(); save(fig, "01_harga_per_sektor"); plt.show()

_log('Pergerakan variabel makro per kelompok')
# %% [markdown]
# ### Pergerakan variabel makro per kelompok

# %%
items = [(g, c) for g, cs in MAKRO.items() for c in cs]
fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
for ax, (g, c) in zip(axes.flat, items):
    ax.plot(df.index, df[c], lw=1, color=sns.color_palette("tab10")[list(MAKRO).index(g)])
    ax.set_title(f"{g} — {c}")
fig.suptitle("Pergerakan Variabel Makroekonomi Global", y=1.0, fontsize=13)
fig.tight_layout(); save(fig, "02_makro_per_kelompok"); plt.show()

_log('Return harian, distribusi, dan uji stasioneritas (ADF)')
# %% [markdown]
# ### Return harian, distribusi, dan uji stasioneritas (ADF)

# %%
# Log-return untuk harga/indeks/kurs/komoditas; selisih biasa untuk US10Y (satuan %)
ret = np.log(df[PRICE_COLS + MACRO_COLS]).diff()
ret["US10Y"] = df["US10Y"].diff()

def adf_p(s):
    s = s.dropna()
    return adfuller(s, autolag="AIC")[1] if len(s) > 30 else np.nan

rows = []
for c in PRICE_COLS + MACRO_COLS:
    r = ret[c].dropna()
    rows.append({"Kelompok": GROUP_OF[c], "Variabel": c,
                 "Mean (%)": r.mean() * 100, "Std (%)": r.std() * 100,
                 "Skewness": stats.skew(r), "Kurtosis (excess)": stats.kurtosis(r),
                 "Jarque-Bera p": stats.jarque_bera(r).pvalue,
                 "ADF p (level)": adf_p(df[c]), "ADF p (return)": adf_p(ret[c])})
ret_stat = pd.DataFrame(rows).set_index("Variabel")
ret_stat["Level stasioner?"]  = np.where(ret_stat["ADF p (level)"]  < 0.05, "Ya", "Tidak")
ret_stat["Return stasioner?"] = np.where(ret_stat["ADF p (return)"] < 0.05, "Ya", "Tidak")
display(ret_stat.round(4))
ret_stat.round(4).to_csv(FIG / "statistik_return_adf.csv")

_log('Sebaran return per kelompok')
# %% [markdown]
# ### Sebaran return per kelompok

# %%
long = ret[PRICE_COLS + MACRO_COLS].melt(var_name="Variabel", value_name="Return").dropna()
long["Kelompok"] = long["Variabel"].map(GROUP_OF)

fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
sns.boxplot(data=long[long["Variabel"].isin(PRICE_COLS)], x="Variabel", y="Return", hue="Kelompok",
            dodge=False, fliersize=1, ax=axes[0])
axes[0].set_title("Sebaran Return Harian IHSG dan Emiten per Sektor")
axes[0].tick_params(axis="x", rotation=45); axes[0].legend(fontsize=7, ncol=2)

r = ret["IHSG"].dropna()
axes[1].hist(r, bins=80, density=True, alpha=0.6, label="Return IHSG")
x = np.linspace(r.min(), r.max(), 300)
axes[1].plot(x, stats.norm.pdf(x, r.mean(), r.std()), "r", lw=1.5, label="Distribusi normal")
axes[1].set_title("Distribusi Return Harian IHSG"); axes[1].legend(fontsize=8)
fig.tight_layout(); save(fig, "03_sebaran_return"); plt.show()

_log('Korelasi return (diurutkan per kelompok)')
# %% [markdown]
# ### Korelasi return (diurutkan per kelompok)

# %%
order = PRICE_COLS + MACRO_COLS
corr = ret[order].corr()

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 6}, square=True, cbar_kws={"shrink": 0.7}, ax=ax)
# Garis pemisah antar kelompok
pos = 0
for g, cs in list(SEKTOR.items()) + list(MAKRO.items()):
    pos += len(cs)
    ax.axhline(pos, color="k", lw=0.8); ax.axvline(pos, color="k", lw=0.8)
ax.set_title("Korelasi Return Harian antar Emiten dan Variabel Makro (dikelompokkan)")
fig.tight_layout(); save(fig, "04_korelasi_return"); plt.show()

# Korelasi terhadap IHSG
ci = corr["IHSG"].drop("IHSG").sort_values()
fig, ax = plt.subplots(figsize=(10, 5))
pal = dict(zip(list(SEKTOR) + list(MAKRO), sns.color_palette("tab20", len(SEKTOR) + len(MAKRO))))
ax.barh(ci.index, ci.values, color=[pal[GROUP_OF[c]] for c in ci.index])
ax.axvline(0, color="k", lw=0.8)
ax.set_title("Korelasi Return Harian terhadap Return IHSG")
handles = [plt.Rectangle((0, 0), 1, 1, color=pal[g]) for g in pal if g != "Indeks"]
ax.legend(handles, [g for g in pal if g != "Indeks"], fontsize=7, loc="lower right")
fig.tight_layout(); save(fig, "05_korelasi_terhadap_ihsg"); plt.show()

_log('Volatilitas IHSG dibandingkan dengan VIX')
# %% [markdown]
# ### Volatilitas IHSG dibandingkan dengan VIX

# %%
vol = ret["IHSG"].rolling(22).std() * np.sqrt(252) * 100
fig, ax1 = plt.subplots(figsize=(14, 4.5))
ax1.plot(vol.index, vol, lw=1, label="Volatilitas IHSG (rolling 22 hari, % tahunan)")
ax1.set_ylabel("Volatilitas IHSG (%)")
ax2 = ax1.twinx()
ax2.plot(df.index, df["VIX"], lw=0.8, color="tab:red", alpha=0.6, label="VIX")
ax2.set_ylabel("VIX"); ax2.grid(False)
lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
ax1.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")
ax1.set_title(f"Volatilitas IHSG vs VIX (korelasi: {vol.corr(df['VIX']):.2f})")
fig.tight_layout(); save(fig, "06_volatilitas_ihsg_vix"); plt.show()

_log('Cakupan berita per kelompok entitas')
# %% [markdown]
# ### Cakupan berita per kelompok entitas

# %%
ents = [(g, e) for g, es in SENT_GROUP.items() for e in es]
cov = pd.DataFrame([{
    "Kelompok": g, "Entitas": e,
    "Total berita": int(df[f"n_{e}"].sum()),
    "Hari ada berita (%)": (df[f"n_{e}"] > 0).mean() * 100,
    "Rata-rata sentimen (hari ada berita)": df.loc[df[f"n_{e}"] > 0, f"sent_{e}"].mean(),
    "Std sentimen": df.loc[df[f"n_{e}"] > 0, f"sent_{e}"].std(),
} for g, e in ents])
display(cov.round(3))
cov.round(4).to_csv(FIG / "cakupan_sentimen.csv", index=False)

pal_s = dict(zip(SENT_GROUP, sns.color_palette("tab20", len(SENT_GROUP))))
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
axes[0].bar(cov["Entitas"], cov["Hari ada berita (%)"], color=cov["Kelompok"].map(pal_s))
axes[0].set_title("Persentase Hari Bursa yang Memiliki Berita per Entitas")
axes[0].tick_params(axis="x", rotation=60)
axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=pal_s[g]) for g in SENT_GROUP], SENT_GROUP.keys(), fontsize=7, ncol=2)

yearly = pd.DataFrame({g: sum(df[f"n_{e}"] for e in es).groupby(df.index.year).sum()
                       for g, es in SENT_GROUP.items()})
yearly.plot(kind="bar", stacked=True, ax=axes[1], color=[pal_s[g] for g in yearly.columns], width=0.8, legend=False)
axes[1].set_title("Jumlah Berita per Tahun per Kelompok"); axes[1].set_xlabel("Tahun")
fig.tight_layout(); save(fig, "07_cakupan_berita"); plt.show()

_log('Tren sentimen bulanan per kelompok')
# %% [markdown]
# ### Tren sentimen bulanan per kelompok

# %%
def monthly_sent(es):
    num = sum(df[f"sent_{e}"] * df[f"n_{e}"] for e in es).resample("ME").sum()
    den = sum(df[f"n_{e}"] for e in es).resample("ME").sum()
    return (num / den).where(den > 0)            # rata-rata tertimbang jumlah berita

gs = list(SENT_GROUP.items())
nrow = int(np.ceil(len(gs) / 3))
fig, axes = plt.subplots(nrow, 3, figsize=(16, 2.8 * nrow), sharex=True, sharey=True)
for ax, (g, es) in zip(axes.flat, gs):
    m = monthly_sent(es)
    ax.bar(m.index, m.values, width=25, color=np.where(m.values >= 0, "tab:green", "tab:red"))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"{g} ({', '.join(es)})", fontsize=9)
for ax in axes.flat[len(gs):]:
    ax.set_visible(False)
fig.suptitle("Rata-rata Sentimen Bulanan per Kelompok (tertimbang jumlah berita)", y=1.0, fontsize=13)
fig.tight_layout(); save(fig, "08_sentimen_bulanan"); plt.show()

_log('Hubungan sentimen dengan return (hari yang sama dan hari berikutnya)')
# %% [markdown]
# ### Hubungan sentimen dengan return (hari yang sama dan hari berikutnya)

# %%
r_ihsg = ret["IHSG"]
rows = []
for g, e in ents:
    m = df[f"n_{e}"] > 0
    s = df[f"sent_{e}"]
    row = {"Kelompok": g, "Entitas": e, "Hari ada berita": int(m.sum()),
           "corr(sent_t, ret IHSG_t)":   s[m].corr(r_ihsg[m]),
           "corr(sent_t, ret IHSG_t+1)": s[m].corr(r_ihsg.shift(-1)[m])}
    if e in PRICE_COLS:                                   # sentimen emiten vs return emiten itu sendiri
        row["corr(sent_t, ret emiten_t)"]   = s[m].corr(ret[e][m])
        row["corr(sent_t, ret emiten_t+1)"] = s[m].corr(ret[e].shift(-1)[m])
    rows.append(row)
lead = pd.DataFrame(rows)
display(lead.round(3))
lead.round(4).to_csv(FIG / "korelasi_sentimen_return.csv", index=False)

hm = lead.set_index("Entitas")[[c for c in lead.columns if c.startswith("corr")]]
fig, ax = plt.subplots(figsize=(9, 8))
sns.heatmap(hm, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
ax.set_title("Korelasi Sentimen Harian dengan Return (hanya hari yang memiliki berita)")
fig.tight_layout(); save(fig, "09_korelasi_sentimen_return"); plt.show()

print("Semua grafik & tabel tersimpan di:", FIG)


_log('2. Preprocessing')
# %% [markdown]
# ## 2. Preprocessing
# Perbaikan dibanding versi sebelumnya:
# 1. **Indikator teknikal dibuat stasioner** (rasio terhadap harga: jarak ke SMA/EMA, MACD/harga, RSI terpusat, %B dan lebar Bollinger).
#    Versi lama memasukkan level SMA/EMA/BB (non-stasioner) sehingga skala data latih dan uji berbeda jauh.
# 2. **Fitur sentimen diperkaya**: skor net sentiment dan jumlah berita per entitas (seperti versi lama), ditambah penanda
#    ada berita (*has_news*), *abnormal news volume*
#    (log jumlah berita dikurangi rata-rata 260 hari sebelumnya, karena volume berita naik dari tahun ke tahun),
#    sentimen agregat emiten/makro (tertimbang jumlah berita), dan memori sentimen pasar (EMA 5 & 22 hari).
# 3. **Fitur dikelompokkan per modalitas** (Harga, Makro, Teknikal, Sentimen, Rezim) agar bisa dipakai oleh strategi fusion yang berbeda.
# 4. **HMM rezim di-fit ulang per fold** (bukan sekali pada data s.d. 2024) supaya tidak ada kebocoran parameter ke fold awal,
#    dan **dibuat per horizon** (Bagian 3).

# %%
from statsmodels.tsa.stattools import kpss
from arch.unitroot import PhillipsPerron

dom = pd.read_csv(DATA_DIR / "close_domestik.csv", parse_dates=["Date"], index_col="Date")
mac = pd.read_csv(DATA_DIR / "close_makro.csv",    parse_dates=["Date"], index_col="Date")
raw = pd.concat([dom[DOM], mac[MACRO]], axis=1, sort=True)

IDX_TRADING = dom.index[dom["IHSG"].notna()]
BDAYS = pd.bdate_range(START, END)
px = raw.reindex(raw.index.union(BDAYS)).sort_index()

neg = px["WTI_OIL"] <= 0
print("WTI <= 0 diganti nilai sebelumnya:", list(px.index[neg].date))
px.loc[neg, "WTI_OIL"] = np.nan
for c in px.columns:
    fv = px[c].first_valid_index()
    px.loc[fv:, c] = px.loc[fv:, c].ffill()
px = px.reindex(BDAYS)
for c in IPO:
    px[f"listed_{c}"] = px[c].notna().astype(int)
start_ok = max(px[c].first_valid_index() for c in DOM + MACRO if c not in IPO)
px = px.loc[start_ok:]
px["is_trading_day"] = px.index.isin(IDX_TRADING).astype(int)
print(f"Kalender: {len(px):,} hari kerja ({px.index.min().date()} s.d. {px.index.max().date()}) | "
      f"hari kerja non-bursa (forward fill): {(px['is_trading_day'] == 0).sum()}")

_log('2.1 Log-return dan uji stasioneritas (ADF + KPSS + Phillips-Perron)')
# %% [markdown]
# ### 2.1 Log-return dan uji stasioneritas (ADF + KPSS + Phillips-Perron)
# ADF/PP: H0 = ada *unit root*; KPSS: H0 = stasioner. Kesimpulan kuat bila ADF & PP menolak H0 dan KPSS tidak menolak H0.

# %%
lr = np.log(px[DOM + MACRO]).diff()
for c in IPO:
    lr[c] = lr[c].fillna(0.0)
lr = lr.iloc[1:]
lr.columns = [f"lr_{c}" for c in lr.columns]
logvix = np.log(px["VIX"]).rename("log_VIX")

def unit_root_row(s):
    s = s.dropna()
    adf_s, adf_p, *_ = adfuller(s, regression="ct", autolag="AIC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp_s, kp_p, *_ = kpss(s, regression="ct", nlags="auto")
    pp = PhillipsPerron(s, trend="ct")
    return adf_s, adf_p, kp_s, kp_p, pp.stat, pp.pvalue

rows = []
for c in DOM + MACRO:
    lvl = np.log(px[c].dropna())
    ret = lr[f"lr_{c}"][px[c].reindex(lr.index).notna()]
    a = unit_root_row(lvl); b = unit_root_row(ret)
    rows.append({"Variabel": c, "ADF p (log level)": a[1], "KPSS p (log level)": a[3], "PP p (log level)": a[5],
                 "ADF p (return)": b[1], "KPSS p (return)": b[3], "PP p (return)": b[5]})
ur = pd.DataFrame(rows).set_index("Variabel")
ur["Level stasioner?"]  = np.where((ur["ADF p (log level)"] < .05) & (ur["KPSS p (log level)"] > .05), "Ya", "Tidak")
ur["Return stasioner?"] = np.where((ur["ADF p (return)"] < .05) & (ur["PP p (return)"] < .05), "Ya", "Tidak")
savetab(ur.round(4), "T01_uji_unit_root")
ur.round(4).to_csv(OUT / "uji_adf_ct.csv")                     # nama file versi lama
display(ur.round(4))

_log('2.2 Fitur sentimen')
# %% [markdown]
# ### 2.2 Fitur sentimen
# Jika file skor per artikel (`sentimen/skor_entitas.parquet`) tersedia, agregasi harian dibangun ulang dengan aturan
# *cut-off* 16.00 WIB (berita setelah penutupan bursa dialihkan ke hari bursa berikutnya). Jika tidak, dipakai kolom
# `sent_*` dan `n_*` dari `dataset_gabungan.csv`.

# %%
SENT_PARQUET = BASE / "sentimen" / "skor_entitas.parquet"
if SENT_PARQUET.exists():
    scored = pd.read_parquet(SENT_PARQUET)
    pubs = (pd.read_parquet(BASE / "merged" / "berita_gabungan.parquet", columns=["url", "published_wib"])
              .drop_duplicates("url"))
    scored = scored.merge(pubs, on="url", how="left")
    scored = scored[scored["entity"].isin(SENT_ENT)].copy()
    pub = pd.to_datetime(scored["published_wib"]).fillna(pd.to_datetime(scored["date_wib"]))
    day = pub.dt.normalize()
    after_close = (pub - day) >= pd.Timedelta(hours=16)
    ref = (day + pd.to_timedelta(after_close.astype(int), unit="D")).values
    pos = IDX_TRADING.searchsorted(ref, side="left"); ok = pos < len(IDX_TRADING)
    scored = scored[ok].copy(); scored["trade_date"] = IDX_TRADING[pos[ok]]
    daily = scored.groupby(["trade_date", "entity"]).agg(sent=("score", "mean"), n=("score", "size")).reset_index()
    sraw = daily.pivot(index="trade_date", columns="entity", values=["sent", "n"])
    sraw.columns = [f"{a}_{b}" for a, b in sraw.columns]
    SENT_SOURCE = "skor_entitas.parquet (cut-off 16.00 WIB)"
else:
    sraw = pd.read_csv(DATA, parse_dates=["Date"], index_col="Date")
    sraw = sraw[[c for c in sraw if c.startswith(("sent_", "n_"))]]
    SENT_SOURCE = "dataset_gabungan.csv"
sraw = sraw.reindex(px.index).fillna(0)
for e in SENT_ENT:
    for pre in ["sent", "n"]:
        if f"{pre}_{e}" not in sraw:
            sraw[f"{pre}_{e}"] = 0.0

sent = pd.DataFrame(index=px.index)
for e in SENT_ENT:
    sent[f"sent_{e}"] = sraw[f"sent_{e}"]
for e in SENT_ENT:                                            # abnormal news volume (atensi berita)
    ln = np.log1p(sraw[f"n_{e}"])
    sent[f"nv_{e}"] = (ln - ln.rolling(260, min_periods=22).mean().shift(1)).fillna(0.0)
for e in SENT_ENT:                                            # jumlah berita (news_count, seperti versi lama)
    sent[f"n_{e}"] = sraw[f"n_{e}"].astype(float)
for e in SENT_ENT:                                            # penanda ada berita (has_news)
    sent[f"hn_{e}"] = (sraw[f"n_{e}"] > 0).astype(float)
def wmean(ents):
    num = sum(sraw[f"sent_{e}"] * sraw[f"n_{e}"] for e in ents); den = sum(sraw[f"n_{e}"] for e in ents)
    return (num / den.replace(0, np.nan)).fillna(0.0)
sent["sent_AGG_EMITEN"] = wmean(EMITEN)
sent["sent_AGG_MAKRO"]  = wmean(MACRO)
m_has = sraw["n_MARKET"] > 0
for hl in [5, 22]:                                             # memori sentimen pasar (EMA hanya dari hari ber-berita)
    sent[f"sent_MARKET_ema{hl}"] = sraw["sent_MARKET"].where(m_has).ewm(halflife=hl, ignore_na=True).mean().fillna(0.0)
N_NEWS = sraw[[f"n_{e}" for e in SENT_ENT]].astype(int)        # dipakai untuk analisis (bukan fitur model)
print(f"Sumber sentimen: {SENT_SOURCE} | fitur sentimen: {sent.shape[1]}")

_log('2.2b Modalitas Teks: embedding *full_text* berita')
# %% [markdown]
# ### 2.2b Modalitas Teks: embedding *full_text* berita
# Skor sentimen hanya menyimpan satu angka (P(pos) − P(neg)) per entitas; isi semantik berita (topik, peristiwa, narasi) hilang.
# Modalitas **Teks** menyimpan isi tersebut sebagai vektor:
# 1. Teks artikel = judul + *full_text* yang dibersihkan dari *boilerplate*, dipotong per ±200 kata (maks. 4 potongan).
# 2. Tiap potongan di-*embed* dengan *sentence encoder* multibahasa (`TEXT_MODEL`), lalu dirata-ratakan menjadi embedding artikel.
#    Jika pustaka/model tidak tersedia (mis. tanpa internet), dipakai cadangan offline LSA (TF-IDF hashing + SVD).
# 3. Artikel dialokasikan ke hari bursa dengan aturan yang sama dengan sentimen (setelah 16.00 WIB / akhir pekan → hari bursa berikutnya).
# 4. Agregasi harian dua level: **per sumber** (Detik = ID, Yahoo = EN) dan **per entitas**. Label entitas per artikel diambil
#    dari `sentimen/skor_entitas.parquet` (sama dengan modalitas Sentimen); cadangan bila file itu tidak ada: `affected_emitens`.
# 5. Reduksi dimensi PCA di-fit **per fold hanya pada data latih** (Bagian 5) agar tidak ada kebocoran.
#
# Input yang dicari: `merged/berita_gabungan.parquet` berkolom `full_text`; jika tidak ada, semua file .json/.jsonl di folder
# `berita/`, `detik/`, `yahoo/` (rekursif) dengan format hasil n8n (url, source, title, full_text, published_datetime,
# is_relevant, affected_emitens, ...).

# %%
import re
TEXT_RAW_FP = OUT / "text_emb_daily.npz"
TXT_SRC = ["ID", "EN"]
TEXT_DIRS = ["berita", "detik", "yahoo"]                    # folder korpus di bawah BASE (dibaca rekursif)

TEXT_KEYS = ["full_text", "content", "text", "body", "isi", "article"]   # nama kolom teks yang dikenali

# Label entitas per artikel: diambil dari skor_entitas.parquet (deteksi alias per entitas, rata-rata ±1,6 entitas/artikel),
# sumber yang sama dengan modalitas Sentimen. Kolom affected_emitens tidak dipakai bila file itu ada karena terlalu inklusif
# (berita pasar/makro umumnya ditandai berdampak ke hampir semua emiten).
ENT_MAP, ENT_SRC = None, "affected_emitens"
if SENT_PARQUET.exists():
    _se = pd.read_parquet(SENT_PARQUET, columns=["url", "entity"])
    ENT_MAP = _se[_se["entity"].isin(SENT_ENT)].groupby("url")["entity"].agg(lambda x: sorted(set(x))).to_dict()
    ENT_SRC = "skor_entitas"
    del _se
print(f"Label entitas modalitas Teks: {ENT_SRC}" + ("" if ENT_MAP is not None else
      "  (PERINGATAN: affected_emitens cenderung menandai hampir semua emiten; letakkan sentimen/skor_entitas.parquet)"))

def load_any_json(f):
    """JSON standar, JSON Lines, JSON dengan koma berlebih, atau beberapa objek JSON yang ditempel berurutan."""
    txt = open(f, encoding="utf-8", errors="replace").read().strip().lstrip("\ufeff")
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        pass
    try:
        return [json.loads(l) for l in txt.splitlines() if l.strip()]
    except json.JSONDecodeError:
        pass
    t2 = re.sub(r",\s*([\]}])", r"\1", txt).rstrip().rstrip(",")
    for cand in (t2, "[" + t2 + "]"):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    dec, out, i = json.JSONDecoder(), [], 0
    while i < len(txt):
        while i < len(txt) and txt[i] in " \t\r\n,[]":
            i += 1
        if i >= len(txt):
            break
        o, i = dec.raw_decode(txt, i); out.append(o)
    return out

def iter_records(obj):
    """Cari semua dict artikel di struktur apa pun (list, dict bersarang, {'data': [...]}, dst.)."""
    if isinstance(obj, dict):
        if any(k in obj for k in TEXT_KEYS) or ("url" in obj and "title" in obj):
            yield obj
        else:
            for v in obj.values():
                yield from iter_records(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_records(v)

def load_corpus():
    pq = BASE / "merged" / "berita_gabungan.parquet"
    df = None
    if pq.exists():
        df = pd.read_parquet(pq)
        if "full_text" not in df:
            df = None
    if df is None:
        recs, stat = [], {"file": 0, "gagal": [], "record": 0, "tanpa_teks": 0, "kunci": {}}
        for d in TEXT_DIRS:                                   # baca rekursif .json / .jsonl / .ndjson
            root = BASE / d
            if not root.exists():
                continue
            for f in sorted(p for p in root.rglob("*") if p.suffix.lower() in (".json", ".jsonl", ".ndjson")):
                stat["file"] += 1
                try:
                    items = list(iter_records(load_any_json(f)))
                except Exception as ex:
                    stat["gagal"].append(f"{f.name} ({type(ex).__name__}: {str(ex)[:60]})")
                    continue
                for r in items:
                    stat["record"] += 1
                    txt = next((r[k] for k in TEXT_KEYS if isinstance(r.get(k), str) and r[k].strip()), None)
                    if not txt:
                        stat["tanpa_teks"] += 1
                        for k in r:
                            stat["kunci"][k] = stat["kunci"].get(k, 0) + 1
                        continue
                    r = dict(r, full_text=txt); r.setdefault("source", d)   # nama folder sebagai sumber cadangan
                    recs.append(r)
        print(f"Korpus: {stat['file']:,} file dibaca, {len(stat['gagal'])} gagal | {stat['record']:,} record, "
              f"{stat['tanpa_teks']:,} tanpa teks")
        for g in stat["gagal"][:5]:
            print("  gagal:", g)
        if stat["tanpa_teks"]:
            print("  kunci pada record tanpa teks:", sorted(stat["kunci"], key=stat["kunci"].get, reverse=True)[:12])
        if not recs:
            return None
        df = pd.DataFrame(recs)
        print(f"Korpus dibaca dari folder {TEXT_DIRS}: {len(df):,} artikel | per sumber: "
              f"{df['source'].astype(str).str.lower().str.contains('detik').map({True: 'Detik (ID)', False: 'Yahoo/EN'}).value_counts().to_dict()}")
    if "is_relevant" in df:
        df = df[df["is_relevant"].astype(bool)]
    if "url" in df:
        df = df.drop_duplicates("url")
    tcol = next(c for c in ["published_wib", "published_datetime", "published_date", "date_wib"] if c in df)
    col = df[tcol]
    if pd.api.types.is_datetime64_any_dtype(col):
        t = col.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None) if col.dt.tz is not None else col
    else:                                                     # string ber-zona (Z / +hh:mm) -> WIB; tanpa zona dianggap WIB
        rs = col.astype(str).str.strip()
        has_tz = rs.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", regex=True)
        t = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        if has_tz.any():
            t[has_tz] = pd.to_datetime(rs[has_tz], utc=True, errors="coerce", format="mixed").dt.tz_convert("Asia/Jakarta").dt.tz_localize(None)
        if (~has_tz).any():
            t[~has_tz] = pd.to_datetime(rs[~has_tz], errors="coerce", format="mixed")
    src = df.get("source", pd.Series("", index=df.index)).astype(str)
    lang = np.where(src.str.contains("detik", case=False), "ID", "EN")
    def ents(row):
        if ENT_MAP is not None:                               # label entitas yang sama dengan modalitas Sentimen
            return ENT_MAP.get(row.get("url"), [])
        e = row.get("affected_emitens", [])
        if isinstance(e, str) and e.strip().startswith("["):
            try:
                e = __import__("ast").literal_eval(e)
            except (ValueError, SyntaxError):
                pass
        e = list(e) if isinstance(e, (list, tuple, np.ndarray)) else (re.split(r"[,;\s]+", e) if isinstance(e, str) else [])
        th = row.get("ticker_hint", "")
        if isinstance(th, str) and th in SENT_ENT:
            e.append(th)
        return sorted({x for x in e if x in SENT_ENT})
    out = pd.DataFrame({"pub": t, "lang": lang,
                        "title": df.get("title", pd.Series("", index=df.index)).fillna("").astype(str),
                        "body": df["full_text"].fillna("").astype(str)}, index=df.index)
    out["entities"] = [ents(r) for _, r in df.iterrows()]
    return out.dropna(subset=["pub"]).reset_index(drop=True)

BOILER = [r"Oops, something went wrong", r"Tautan telah disalin", r"\(\s*[a-z]{2,4}\s*/\s*[a-z]{2,4}\s*\)", r"\bADVERTISEMENT\b",
          r"SCROLL TO CONTINUE WITH CONTENT", r"\(Editing by[^)]*\)", r"\(Reporting by[^)]*\)"]
def clean_text(title, body):
    b = body
    for p in BOILER:
        b = re.sub(p, " ", b, flags=re.I)
    b = re.sub(r"\s+", " ", b).strip()
    return f"{title}. {b}" if title else b

def chunk_words(text):
    w = text.split()
    return [" ".join(w[i:i + TEXT_CHUNK_WORDS]) for i in range(0, max(len(w), 1), TEXT_CHUNK_WORDS)][:TEXT_MAX_CHUNKS]

def embed_texts(texts, fit_mask):
    chunks, owner = [], []
    for i, t in enumerate(texts):
        for c in chunk_words(t):
            chunks.append(c); owner.append(i)
    owner = np.array(owner)
    try:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(TEXT_MODEL, device="cuda" if __import__("torch").cuda.is_available() else "cpu")
        E = enc.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        kind = TEXT_MODEL
    except Exception as ex:                                   # cadangan offline
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
        from sklearn.decomposition import TruncatedSVD
        print(f"Sentence encoder tidak tersedia ({type(ex).__name__}); memakai LSA offline.")
        Hm = HashingVectorizer(n_features=2 ** 18, alternate_sign=False, ngram_range=(1, 2), norm=None).transform(chunks)
        fit_c = fit_mask[owner]
        tf = TfidfTransformer(sublinear_tf=True).fit(Hm[fit_c])
        Tm = tf.transform(Hm)
        svd = TruncatedSVD(n_components=min(256, Tm.shape[1] - 1, max(2, fit_c.sum() - 1)), random_state=SEED).fit(Tm[fit_c])
        E = svd.transform(Tm); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        kind = "LSA"
    A = np.zeros((len(texts), E.shape[1]), np.float32)
    np.add.at(A, owner, E); A /= np.bincount(owner, minlength=len(texts))[:, None]
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9), kind

def build_text_daily():
    corp = load_corpus()
    if corp is None or len(corp) == 0:
        return None
    day = corp["pub"].dt.normalize()
    after = (corp["pub"] - day) >= pd.Timedelta(hours=16)
    ref = (day + pd.to_timedelta(after.astype(int), unit="D")).values
    pos = IDX_TRADING.searchsorted(ref, side="left"); ok = pos < len(IDX_TRADING)
    corp = corp[ok].copy(); corp["trade_date"] = IDX_TRADING[pos[ok]]
    corp = corp[corp["trade_date"].isin(px.index)].reset_index(drop=True)
    texts = [clean_text(a, b) for a, b in zip(corp["title"], corp["body"])]
    emb, kind = embed_texts(texts, (corp["trade_date"] <= pd.Timestamp(TUNE_END)).values)
    D = emb.shape[1]; T = len(px.index); ti = px.index.get_indexer(corp["trade_date"])
    out = {"dates": px.index.values.astype("datetime64[ns]").astype("int64"), "kind": np.array(kind), "ent_src": np.array(ENT_SRC)}
    for s_ in TXT_SRC:
        m = (corp["lang"] == s_).values
        S = np.zeros((T, D), np.float32); n = np.bincount(ti[m], minlength=T)
        np.add.at(S, ti[m], emb[m]); S /= np.maximum(n, 1)[:, None]
        out[f"src_{s_}"], out[f"n_{s_}"] = S.astype(np.float16), n
    Ent = np.zeros((T, len(SENT_ENT), D), np.float32); nE = np.zeros((T, len(SENT_ENT)), int)
    for i, es in enumerate(corp["entities"]):
        for e in es:
            j = SENT_ENT.index(e); Ent[ti[i], j] += emb[i]; nE[ti[i], j] += 1
    Ent /= np.maximum(nE, 1)[..., None]
    out["ent"], out["n_ent"] = Ent.astype(np.float16), nE
    np.savez_compressed(TEXT_RAW_FP, **out)
    print(f"Embedding teks: {len(corp):,} artikel | encoder: {kind} | dimensi {D}")
    return out

TXT = dict(np.load(TEXT_RAW_FP, allow_pickle=True)) if TEXT_RAW_FP.exists() else None
if TXT is not None:                                  # cache dari run lain (kalender/data berbeda) -> bangun ulang
    _tidx = pd.DatetimeIndex(TXT["dates"].astype("datetime64[ns]"))
    if len(_tidx) != len(px.index) or not (_tidx == px.index).all():
        print(f"Cache embedding teks ({len(_tidx)} hari) tidak cocok dengan kalender saat ini ({len(px.index)} hari) -> dibangun ulang")
        TXT = None
    elif str(TXT.get("ent_src", "affected_emitens")) != ENT_SRC:
        print(f"Cache embedding teks memakai label entitas '{TXT.get('ent_src', 'affected_emitens')}', sekarang '{ENT_SRC}' -> dibangun ulang")
        TXT = None
if TXT is None:
    TXT = build_text_daily()
TEXT_AVAILABLE = TXT is not None
if TEXT_AVAILABLE:
    print(f"Modalitas Teks AKTIF (encoder: {TXT['kind']}, label entitas: {TXT.get('ent_src', 'affected_emitens')}) | "
          f"hari ber-berita ID: {(TXT['n_ID'] > 0).mean():.1%}, EN: {(TXT['n_EN'] > 0).mean():.1%}")
    _cov = pd.Series((TXT["n_ent"] > 0).mean(0), index=SENT_ENT).sort_values(ascending=False)
    print("Porsi hari ber-berita per entitas (Teks):", (_cov * 100).round(1).to_dict())
else:
    print("Korpus full_text tidak ditemukan -> modalitas Teks dinonaktifkan (letakkan merged/berita_gabungan.parquet atau berita/*.json).")

_log('2.3 Indikator teknikal (Tabel 3.8) dalam bentuk stasioner')
# %% [markdown]
# ### 2.3 Indikator teknikal (Tabel 3.8) dalam bentuk stasioner
# Parameter *window* sama dengan Tabel 3.8; default-nya dinyatakan relatif terhadap harga (stasioner). Versi lama (level SMA/EMA/BB)
# tetap tersedia lewat `TECH_FORM = "level"` atau `"both"`.

# %%
def technical(close, p):
    d = {}
    for w in [5, 10, 20, 50]:
        d[f"{p}_SMA{w}_gap"] = close / close.rolling(w).mean() - 1
    ema = {w: close.ewm(span=w, adjust=False, min_periods=w).mean() for w in [12, 26]}
    for w in [12, 26]:
        d[f"{p}_EMA{w}_gap"] = close / ema[w] - 1
    macd = ema[12] - ema[26]
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d[f"{p}_MACD_n"], d[f"{p}_MACDsig_n"], d[f"{p}_MACDhist_n"] = macd / close, sig / close, (macd - sig) / close
    delta = close.diff()
    g = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    l = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rsi = (100 - 100 / (1 + g / l)).where(l > 0, np.where(g > 0, 100.0, 50.0)).where(g.notna())
    d[f"{p}_RSI14_c"] = (rsi - 50) / 50
    mid, sd = close.rolling(20).mean(), close.rolling(20).std()
    up, lo = mid + 2 * sd, mid - 2 * sd
    d[f"{p}_BB_pctb"] = (((close - lo) / (up - lo)).clip(-1, 2) - 0.5).where(sd != 0, 0.0)   # harga datar -> di tengah pita
    d[f"{p}_BB_width"] = (up - lo) / mid
    return pd.DataFrame(d)

def technical_level(close, p):                                   # versi lama (level harga)
    d = {}
    for w in [5, 10, 20, 50]:
        d[f"{p}_SMA{w}"] = close.rolling(w).mean()
    for w in [12, 26]:
        d[f"{p}_EMA{w}"] = close.ewm(span=w, adjust=False, min_periods=w).mean()
    macd = d[f"{p}_EMA12"] - d[f"{p}_EMA26"]
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d[f"{p}_MACD"], d[f"{p}_MACD_signal"], d[f"{p}_MACD_hist"] = macd, sig, macd - sig
    delta = close.diff()
    g = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    l = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    d[f"{p}_RSI14"] = (100 - 100 / (1 + g / l)).where(l > 0, np.where(g > 0, 100.0, 50.0)).where(g.notna())
    mid, sd = close.rolling(20).mean(), close.rolling(20).std()
    d[f"{p}_BB_upper"], d[f"{p}_BB_lower"] = mid + 2 * sd, mid - 2 * sd
    return pd.DataFrame(d)

parts = []
if TECH_FORM in ("stationary", "both"):
    parts += [technical(px[c], c) for c in DOM]
if TECH_FORM in ("level", "both"):
    parts += [technical_level(px[c], c) for c in DOM]
tech = pd.concat(parts, axis=1)
for c in IPO:
    cols = [k for k in tech if k.startswith(f"{c}_")]
    tech[cols] = tech[cols].fillna(0.0)
print(f"Indikator teknikal ({TECH_FORM}):", tech.shape[1], "kolom (", tech.shape[1] // len(DOM), "per deret )")

_log('2.4 Walk-forward cross validation (Gambar 3.6)')
# %% [markdown]
# ### 2.4 Walk-forward cross validation (Gambar 3.6)

# %%
K, VAL, ES, STEP = 10, 260, 65, 130
tune_idx = px.loc[:TUNE_END].index
N = len(tune_idx)
last_train_end = N - VAL - ES
folds = []
for k in range(K):
    te = last_train_end - (K - 1 - k) * STEP
    folds.append({"fold": k + 1,
                  "train_start": tune_idx[0], "train_end": tune_idx[te - 1], "n_train": te,
                  "es_start": tune_idx[te], "es_end": tune_idx[te + ES - 1],
                  "val_start": tune_idx[te + ES], "val_end": tune_idx[te + ES + VAL - 1]})
folds = pd.DataFrame(folds)
hold = px.loc[HOLDOUT_START:END].index
_tune = px.loc[:TUNE_END].index
SPLITS = {int(f.fold): dict(train_end=f.train_end, es_start=f.es_start, es_end=f.es_end,
                             pred_start=f.val_start, pred_end=f.val_end) for f in folds.itertuples()}
SPLITS["holdout"] = dict(train_end=_tune[-66], es_start=_tune[-65], es_end=_tune[-1],
                         pred_start=hold[0], pred_end=hold[-1])
FOLDS_USED = CFG["folds"]
folds.assign(dipakai=folds["fold"].isin(FOLDS_USED)).to_csv(TAB / "T02_walk_forward_folds.csv", index=False)
folds.to_csv(OUT / "walk_forward_folds.csv", index=False)        # nama file versi lama
display(folds.assign(dipakai=folds["fold"].isin(FOLDS_USED)))
print(f"Holdout: {hold.min().date()} s.d. {hold.max().date()} ({len(hold)} hari kerja) | fold dipakai ({MODE}): {FOLDS_USED}")


_log('3. Deteksi Rezim Pasar per Horizon (Gaussian HMM 3-state, kovarians diagonal)')
# %% [markdown]
# ## 3. Deteksi Rezim Pasar per Horizon (Gaussian HMM 3-state, kovarians diagonal)
# Rezim yang relevan untuk prediksi 1 hari berbeda dengan rezim untuk prediksi 1 tahun. Karena itu dibangun **satu HMM per horizon**
# dengan input yang dirata-ratakan pada skala waktu horizon tersebut:
#
# | Horizon | Input HMM (semua hanya memakai informasi s.d. *t*) |
# |---|---|
# | H+1 | log-VIX lag-1 (univariat, sesuai BAB III) |
# | H+5 … H+260 | rata-rata log-VIX lag-1 selama *w = H* hari terakhir dan rata-rata log-return IHSG selama *w* hari terakhir (`HMM_INPUT="vix+ret"`; `"vix"` = log-VIX saja) |
#
# Pelabelan: state dengan rata-rata log-VIX tertinggi = **Crisis**; dari dua state sisanya, state dengan skor
# *z(return) − z(log-VIX)* lebih tinggi = **Bullish**, lainnya **Bearish** (untuk H+1 univariat: log-VIX terendah = Bullish).
# Probabilitas rezim dihitung dengan **forward filtering** (bukan smoothing) sehingga label hari *t* hanya memakai data s.d. *t*.
# HMM di-fit ulang **per fold** memakai data s.d. `train_end` fold tersebut (untuk holdout: s.d. 31-12-2024).

# %%
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
logging.getLogger("hmmlearn").setLevel(logging.ERROR)
REG = ["Bullish", "Bearish", "Crisis"]
REG_COL = {"Bullish": "#2e7d32", "Bearish": "#f9a825", "Crisis": "#c62828"}
REG_DIR = OUT / "regime"; REG_DIR.mkdir(exist_ok=True)

lv1 = logvix.shift(1)
ihsg_r = np.log(px["IHSG"]).diff()
def hmm_input(H):
    if H == 1:
        return pd.DataFrame({"logVIX": lv1})
    mp = max(5, H // 4)
    X = pd.DataFrame({"logVIX": lv1.rolling(H, min_periods=mp).mean()})
    if HMM_INPUT == "vix+ret":
        X["ret"] = ihsg_r.rolling(H, min_periods=mp).mean() * 252
    return X

def fit_hmm(Xf, n_starts):
    qs = [(0.25, 0.70, 0.95), (0.20, 0.60, 0.90), (0.30, 0.75, 0.97), (0.15, 0.55, 0.85)]
    cands = []
    for s in range(n_starts):
        rng = np.random.default_rng(s)
        thr = np.quantile(Xf[:, 0], qs[s % len(qs)])
        k = max(20, len(Xf) // 20)
        means = np.array([Xf[np.argsort(np.abs(Xf[:, 0] - t))[:k]].mean(0) for t in thr])
        if s >= len(qs):
            means = means + rng.normal(0, 0.05, means.shape)
        m = GaussianHMM(n_components=3, covariance_type="diag", n_iter=500, tol=1e-5,
                        random_state=s, init_params="st", params="stmc")
        m.means_ = means; m.covars_ = np.tile(Xf.var(0) / 3, (3, 1))
        try:
            m.fit(Xf)
        except Exception:
            continue
        mu0 = np.sort(m.means_[:, 0])
        cands.append({"seed": s, "loglik": m.score(Xf), "min_gap": np.diff(mu0).min(), "model": m})
    res = pd.DataFrame(cands).sort_values("loglik", ascending=False)
    valid = res[res["min_gap"] > 0.25]
    return (valid if len(valid) else res).iloc[0]

def forward_filter(m, X):
    sd = np.sqrt(np.stack([np.diag(c) for c in m.covars_]))
    logB = np.stack([stats.norm.logpdf(X, m.means_[k], sd[k]).sum(1) for k in range(3)], 1)
    logA = np.log(m.transmat_ + 1e-300)
    al = np.zeros_like(logB)
    a = np.log(m.startprob_ + 1e-300) + logB[0]; al[0] = a - logsumexp(a)
    for t in range(1, len(X)):
        a = logsumexp(al[t - 1][:, None] + logA, axis=0) + logB[t]
        al[t] = a - logsumexp(a)
    return np.exp(al)

def regime_set(key):
    """Probabilitas & label rezim untuk semua horizon, HMM di-fit pada data s.d. train_end split `key`."""
    fp = REG_DIR / f"regime_{MODE}_{HMM_INPUT}_{key}.pkl"
    if fp.exists():
        return pickle.load(open(fp, "rb"))
    fit_end = SPLITS[key]["train_end"] if key != "holdout" else pd.Timestamp(TUNE_END)
    probs, labels, params = {}, {}, []
    for H in HORIZONS:
        Xdf = hmm_input(H).dropna()
        mu, sdv = Xdf.loc[:fit_end].mean(), Xdf.loc[:fit_end].std()
        Z = ((Xdf - mu) / sdv).values
        best = fit_hmm(Z[Xdf.index <= fit_end], CFG["hmm_starts"])
        m = best["model"]
        mvix = m.means_[:, 0] * sdv.iloc[0] + mu.iloc[0]
        crisis = int(np.argmax(mvix)); rest = [k for k in range(3) if k != crisis]
        if Xdf.shape[1] == 1:
            bull, bear = sorted(rest, key=lambda k: mvix[k])
        else:                                                  # skor komposit (unit-z): return tinggi & VIX rendah = Bullish
            bear, bull = sorted(rest, key=lambda k: m.means_[k, 1] - m.means_[k, 0])
        order = [bull, bear, crisis]
        P = forward_filter(m, Z)[:, order]
        pr = pd.DataFrame(P, index=Xdf.index, columns=[f"rg{H}_{r}" for r in REG])
        probs[H] = pr
        labels[H] = pd.Series(np.array(REG)[P.argmax(1)], index=Xdf.index, name=f"lab{H}")
        for j, k in enumerate(order):
            params.append({"H": H, "rezim": REG[j], "mean log-VIX": mvix[k], "VIX≈": np.exp(mvix[k]),
                           "mean ret (ann.)": (m.means_[k, 1] * sdv.iloc[1] + mu.iloc[1]) if Xdf.shape[1] > 1 else np.nan,
                           "p bertahan": m.transmat_[k, k], "durasi harapan (hari)": 1 / (1 - m.transmat_[k, k] + 1e-12),
                           "loglik": best["loglik"]})
    out = {"probs": pd.concat(probs.values(), axis=1), "labels": pd.concat(labels.values(), axis=1),
           "params": pd.DataFrame(params)}
    pickle.dump(out, open(fp, "wb"))
    return out

t0 = time.time()
REGIME = {k: regime_set(k) for k in FOLDS_USED + ["holdout"]}
print(f"HMM per horizon selesai untuk {len(REGIME)} split ({time.time() - t0:.0f} dtk)")
hp = REGIME["holdout"]["params"]
savetab(hp.round(4), "T03_parameter_hmm_per_horizon", index=False)
display(hp.round(3))

_log('3.1 Rezim harian H+1 (sesuai BAB III 3.6 / Gambar 3.7): IHSG & log-VIX, statistik, transisi, komposisi per tahun')
# %% [markdown]
# ### 3.1 Rezim harian H+1 (sesuai BAB III 3.6 / Gambar 3.7): IHSG & log-VIX, statistik, transisi, komposisi per tahun

# %%
RG = REGIME["holdout"]
trade = px["is_trading_day"] == 1
reg_t = RG["labels"]["lab1"].reindex(px.index)[trade].dropna()          # analisis hanya pada hari bursa
r_t = lr["lr_IHSG"].reindex(reg_t.index)
px_t = px["IHSG"].reindex(reg_t.index)
vix_t = px["VIX"].reindex(reg_t.index)

def shade(ax, reg):
    reg = reg.dropna()
    blk = (reg != reg.shift()).cumsum()
    for _, seg in reg.groupby(blk):
        ax.axvspan(seg.index[0], seg.index[-1], color=REG_COL[seg.iloc[0]], alpha=0.22, lw=0)

fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
axes[0].plot(px_t.index, px_t, color="k", lw=0.9); shade(axes[0], reg_t)
axes[0].set_title("IHSG dengan arsiran rezim pasar (H+1)"); axes[0].set_ylabel("IHSG")
axes[1].plot(vix_t.index, np.log(vix_t), color="k", lw=0.8); shade(axes[1], reg_t)
axes[1].set_title("log-VIX (input HMM) dengan arsiran rezim pasar"); axes[1].set_ylabel("log-VIX")
axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=REG_COL[r], alpha=0.4) for r in REG], REG, loc="upper left")
fig.tight_layout(); save(fig, "R1_ihsg_vix_rezim", FIGR); plt.show()

stat = pd.DataFrame({
    "Hari": reg_t.value_counts(), "Porsi (%)": reg_t.value_counts(normalize=True) * 100,
    "Mean return (%)": r_t.groupby(reg_t).mean() * 100, "Std return (%)": r_t.groupby(reg_t).std() * 100,
    "Hari naik (%)": (r_t > 0).groupby(reg_t).mean() * 100,
    "Return terburuk (%)": r_t.groupby(reg_t).min() * 100, "Return terbaik (%)": r_t.groupby(reg_t).max() * 100,
    "Rata-rata VIX": vix_t.groupby(reg_t).mean()}).reindex(REG)
blk = (reg_t != reg_t.shift()).cumsum(); dur = reg_t.groupby(blk).agg(["first", "size"])
stat["Episode"] = dur.groupby("first").size().reindex(REG)
stat["Durasi rata-rata (hari)"] = dur.groupby("first")["size"].mean().reindex(REG)
stat["Durasi maks (hari)"] = dur.groupby("first")["size"].max().reindex(REG)
savetab(stat.round(4), "T03b_statistik_rezim_harian"); display(stat.round(3))
trans1 = pd.crosstab(reg_t.shift(1), reg_t, normalize="index").reindex(index=REG, columns=REG)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1.1, 1, 1.4]})
sns.boxplot(x=reg_t, y=r_t * 100, hue=reg_t, order=REG, hue_order=REG, palette=REG_COL, legend=False, fliersize=1.5, ax=axes[0])
axes[0].set_title("Log-return harian IHSG per rezim"); axes[0].set_xlabel(""); axes[0].set_ylabel("Return (%)")
sns.heatmap(trans1, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=axes[1])
axes[1].set_title("Matriks transisi empiris"); axes[1].set_xlabel("ke"); axes[1].set_ylabel("dari")
year = pd.crosstab(reg_t.index.year, reg_t, normalize="index").reindex(columns=REG) * 100
year.plot(kind="bar", stacked=True, color=[REG_COL[r] for r in REG], width=0.85, ax=axes[2], legend=False)
axes[2].set_title("Komposisi rezim per tahun (%)"); axes[2].set_xlabel(""); axes[2].legend(REG, fontsize=8, loc="lower left")
fig.tight_layout(); save(fig, "R2_statistik_rezim", FIGR); plt.show()

# %% [markdown]
# Return kumulatif H hari ke depan menurut rezim **harian** di titik asal, dan komposisi rezim harian di dalam jendela t+1..t+H
# (analisis versi lama, dipertahankan sebagai pembanding rezim per horizon di bawah).

# %%
lr_tr = r_t.values; rows, long_ = [], []
for H in HORIZONS:
    fwd = pd.Series(np.convolve(lr_tr, np.ones(H), "valid")[1:], index=reg_t.index[:len(lr_tr) - H])
    g = fwd.groupby(reg_t.reindex(fwd.index))
    for r in REG:
        v = g.get_group(r) if r in g.groups else pd.Series(dtype=float)
        rows.append({"H": H, "Rezim": r, "n_origin": len(v), "Mean (%)": v.mean() * 100, "Median (%)": v.median() * 100,
                     "Std (%)": v.std() * 100, "Peluang naik (%)": (v > 0).mean() * 100,
                     "P5 (%)": v.quantile(0.05) * 100, "P95 (%)": v.quantile(0.95) * 100})
    long_.append(pd.DataFrame({"H": f"H+{H}", "Rezim": reg_t.reindex(fwd.index).values, "Return": fwd.values * 100}))
fwd_tab = pd.DataFrame(rows); savetab(fwd_tab.round(4), "T03c_return_kumulatif_rezim_harian", index=False)
display(fwd_tab.pivot(index="H", columns="Rezim", values=["Mean (%)", "Std (%)", "Peluang naik (%)"]).reindex(columns=REG, level=1).round(2))
long_ = pd.concat(long_, ignore_index=True)
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, H in zip(axes.flat, HORIZONS):
    d = long_[long_["H"] == f"H+{H}"]
    sns.boxplot(data=d, x="Rezim", y="Return", hue="Rezim", order=REG, hue_order=REG, palette=REG_COL, legend=False, fliersize=1, ax=ax)
    ax.axhline(0, color="k", lw=0.6)
    sub = fwd_tab[fwd_tab["H"] == H].set_index("Rezim")
    ax.set_xticks(range(len(REG))); ax.set_xticklabels([f"{r}\nnaik {sub.loc[r, 'Peluang naik (%)']:.0f}%" for r in REG])
    ax.set_title(f"H+{H}: return kumulatif {H} hari ke depan"); ax.set_xlabel(""); ax.set_ylabel("Return kumulatif (%)")
fig.suptitle("Distribusi Return Kumulatif IHSG per Horizon menurut Rezim Harian di Titik Asal", y=1.01, fontsize=13)
fig.tight_layout(); save(fig, "R3_return_horizon_rezim_harian", FIGR); plt.show()

codes = reg_t.map({r: i for i, r in enumerate(REG)}).values; rows = []
for H in HORIZONS:
    for i0, r0 in enumerate(REG):
        idx = np.where(codes[:len(codes) - H] == i0)[0]
        if len(idx) == 0:
            continue
        win = np.stack([codes[i + 1: i + 1 + H] for i in idx])
        rows.append({"H": H, "Rezim awal": r0, **{f"% {REG[j]}": (win == j).mean() * 100 for j in range(3)},
                     "Rezim tetap sepanjang jendela (%)": (win == i0).all(axis=1).mean() * 100})
comp = pd.DataFrame(rows); savetab(comp.round(3), "T03d_komposisi_rezim_dalam_horizon", index=False); display(comp.round(1))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), sharey=True)
for ax, r0 in zip(axes, REG):
    c = comp[comp["Rezim awal"] == r0].set_index("H")[[f"% {r}" for r in REG]]
    if c.empty:
        ax.set_visible(False); continue
    c.index = [f"H+{h}" for h in c.index]
    c.plot(kind="bar", stacked=True, color=[REG_COL[r] for r in REG], width=0.8, ax=ax, legend=False)
    for i, h in enumerate(comp[comp["Rezim awal"] == r0]["H"]):
        v = comp[(comp["Rezim awal"] == r0) & (comp["H"] == h)]["Rezim tetap sepanjang jendela (%)"].iloc[0]
        ax.text(i, 101, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_title(f"Titik asal: {r0}\n(angka = rezim tetap sepanjang jendela)", fontsize=10); ax.set_ylim(0, 110); ax.tick_params(axis="x", rotation=0)
axes[0].set_ylabel("Porsi hari dalam jendela (%)"); axes[0].legend(REG, fontsize=8, loc="lower left")
fig.suptitle("Komposisi Rezim Harian di dalam Jendela Prediksi per Horizon", y=1.04, fontsize=13)
fig.tight_layout(); save(fig, "R4_komposisi_rezim_horizon", FIGR); plt.show()

_log('3.2 Visualisasi rezim per horizon (HMM holdout: fit s.d. 2024)')
# %% [markdown]
# ### 3.2 Visualisasi rezim per horizon (HMM holdout: fit s.d. 2024)

# %%
ihsg_lvl = px["IHSG"]

fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(15, 2.1 * len(HORIZONS)), sharex=True)
for ax, H in zip(axes, HORIZONS):
    lab = RG["labels"][f"lab{H}"][trade.reindex(RG["labels"].index).fillna(False).astype(bool)]
    ax.plot(ihsg_lvl.index, ihsg_lvl, color="k", lw=0.7); shade(ax, lab)
    ax.set_ylabel(f"H+{H}"); ax.axvline(pd.Timestamp(HOLDOUT_START), color="b", ls="--", lw=0.8)
    ax.set_title(f"Rezim untuk horizon H+{H} ({H_NAME[H]})", fontsize=9, loc="left")
axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=REG_COL[r], alpha=0.4) for r in REG], REG, loc="upper left", ncol=3, fontsize=8)
fig.suptitle("IHSG dengan arsiran rezim pasar per horizon (garis biru = awal holdout)", y=1.0)
fig.tight_layout(); save(fig, "R5_rezim_per_horizon", FIGR); plt.show()

_log('3.3 Statistik rezim per horizon: porsi, durasi episode, return kumulatif ke depan, dan uji beda antar rezim')
# %% [markdown]
# ### 3.3 Statistik rezim per horizon: porsi, durasi episode, return kumulatif ke depan, dan uji beda antar rezim
# Uji: **Kruskal-Wallis** (median return kumulatif sama di 3 rezim?), **Levene** (varians sama?),
# **Chi-square** (peluang naik sama?). Karena jendela tumpang tindih, uji ini bersifat deskriptif (p-value cenderung terlalu kecil);
# karena itu juga dilaporkan versi **non-overlapping** (origin tiap H hari).

# %%
lr_ihsg_all = lr["lr_IHSG"]
rows = []
for H in HORIZONS:
    lab = RG["labels"][f"lab{H}"].reindex(px.index)
    fwd = lr_ihsg_all[::-1].rolling(H).sum()[::-1].shift(-1)            # sum r_{t+1..t+H}
    d = pd.DataFrame({"lab": lab, "fwd": fwd})[trade].dropna()
    blk = (d["lab"] != d["lab"].shift()).cumsum()
    dur = d.groupby(blk)["lab"].agg(["first", "size"])
    groups = [d.loc[d["lab"] == r, "fwd"].values for r in REG if (d["lab"] == r).sum() > 5]
    dn = d.iloc[::H]
    gn = [dn.loc[dn["lab"] == r, "fwd"].values for r in REG if (dn["lab"] == r).sum() > 2]
    kw = stats.kruskal(*groups).pvalue if len(groups) > 1 else np.nan
    kwn = stats.kruskal(*gn).pvalue if len(gn) > 1 else np.nan
    lev = stats.levene(*groups).pvalue if len(groups) > 1 else np.nan
    ct = pd.crosstab(d["lab"], d["fwd"] > 0)
    chi = stats.chi2_contingency(ct)[1] if ct.shape == (3, 2) else np.nan
    for r in REG:
        v = d.loc[d["lab"] == r, "fwd"]
        rows.append({"H": H, "Rezim": r, "Porsi hari (%)": (d["lab"] == r).mean() * 100,
                     "Episode": int((dur["first"] == r).sum()), "Durasi rata2 (hari)": dur.loc[dur["first"] == r, "size"].mean(),
                     "Mean fwd ret (%)": v.mean() * 100, "Std fwd ret (%)": v.std() * 100,
                     "P(naik) (%)": (v > 0).mean() * 100, "Sharpe fwd (ann.)": v.mean() / v.std() * np.sqrt(252 / H) if v.std() > 0 else np.nan,
                     "KW p": kw, "KW p (non-overlap)": kwn, "Levene p": lev, "Chi2 p(naik)": chi})
reg_stat = pd.DataFrame(rows)
savetab(reg_stat.round(4), "T04_statistik_rezim_per_horizon", index=False)
display(reg_stat.round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ["Mean fwd ret (%)", "P(naik) (%)", "Std fwd ret (%)"]):
    piv = reg_stat.pivot(index="H", columns="Rezim", values=col)[REG]
    piv.index = [f"H+{h}" for h in piv.index]
    piv.plot(kind="bar", color=[REG_COL[r] for r in REG], ax=ax, width=0.8, legend=ax is axes[0])
    ax.set_title(col + " menurut rezim di titik asal (rezim horizon-spesifik)", fontsize=9); ax.tick_params(axis="x", rotation=0)
    if col == "P(naik) (%)": ax.axhline(50, color="k", lw=0.7)
fig.tight_layout(); save(fig, "R6_return_ke_depan_per_rezim_horizon", FIGR); plt.show()

_log('3.4 Keselarasan rezim antar horizon dan matriks transisi')
# %% [markdown]
# ### 3.4 Keselarasan rezim antar horizon dan matriks transisi
# Seberapa sering rezim jangka pendek sama dengan rezim jangka panjang (Cramér's V) — memperlihatkan bahwa rezim memang
# berbeda per horizon.

# %%
def cramers_v(a, b):
    ct = pd.crosstab(a, b); chi2 = stats.chi2_contingency(ct)[0]
    n = ct.values.sum(); r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))
L_tr = RG["labels"][trade.reindex(RG["labels"].index).fillna(False).astype(bool)].dropna()
cv = pd.DataFrame([[cramers_v(L_tr[f"lab{a}"], L_tr[f"lab{b}"]) for b in HORIZONS] for a in HORIZONS],
                  index=[f"H+{h}" for h in HORIZONS], columns=[f"H+{h}" for h in HORIZONS])
agree = pd.DataFrame([[(L_tr[f"lab{a}"] == L_tr[f"lab{b}"]).mean() * 100 for b in HORIZONS] for a in HORIZONS],
                     index=cv.index, columns=cv.columns)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.heatmap(cv, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[0]); axes[0].set_title("Cramér's V antar label rezim horizon")
sns.heatmap(agree, annot=True, fmt=".0f", cmap="Greens", vmin=0, vmax=100, ax=axes[1]); axes[1].set_title("Kesamaan label (%)")
fig.tight_layout(); save(fig, "R7_kesamaan_rezim_antar_horizon", FIGR); plt.show()
savetab(cv.round(3), "T05_cramers_v_rezim")

trans = {H: pd.crosstab(L_tr[f"lab{H}"].shift(1), L_tr[f"lab{H}"], normalize="index").reindex(index=REG, columns=REG)
         for H in HORIZONS}
fig, axes = plt.subplots(1, len(HORIZONS), figsize=(18, 3.2))
for ax, H in zip(axes, HORIZONS):
    sns.heatmap(trans[H], annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax, annot_kws={"size": 7})
    ax.set_title(f"Transisi H+{H}", fontsize=9); ax.set_xlabel("ke"); ax.set_ylabel("dari")
fig.tight_layout(); save(fig, "R8_transisi_per_horizon", FIGR); plt.show()


_log('4. Uji Statistik pada Data (sebelum pemodelan)')
# %% [markdown]
# ## 4. Uji Statistik pada Data (sebelum pemodelan)
# Tujuan: mengetahui seberapa besar ruang prediktabilitas yang memang ada pada data, sehingga hasil model dapat dibaca secara ekonomi.
#
# | Uji | Pertanyaan |
# |---|---|
# | Ljung-Box (return) | Apakah return IHSG *white noise* (tidak ada autokorelasi linier)? |
# | Ljung-Box (return²), ARCH-LM | Apakah ada *volatility clustering*? |
# | BDS | Apakah ada dependensi non-linier (justifikasi model non-linier)? |
# | Variance Ratio Lo-MacKinlay per horizon | Apakah harga IHSG mengikuti *random walk* pada skala 5 … 260 hari? |
# | Runs test | Apakah urutan tanda return acak? |
# | Jarque-Bera | Apakah return berdistribusi normal? |
# | Granger (HAC) | Apakah sentimen/makro/emiten mendahului IHSG, dan sebaliknya? |
# | Event study sentimen | Apakah berita ekstrem diikuti *abnormal return*? |
# | Engle-Granger | Apakah harga emiten berkointegrasi dengan IHSG (hubungan jangka panjang)? |
# | Stabilitas beta antar rezim | Apakah beta emiten terhadap IHSG berubah antar rezim (penting untuk pendekatan top-down)? |

# %%
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import bds, coint
from statsmodels.sandbox.stats.runs import runstest_1samp
from arch.unitroot import VarianceRatio

TD = px.index[px["is_trading_day"] == 1]
r_td = lr.reindex(TD).dropna(how="all")                       # return hanya hari bursa
logp_td = np.log(px.loc[TD, DOM])

rows = []
for c in DOM:
    r = r_td[f"lr_{c}"]; r = r[px.loc[r.index, c].notna()] if c in IPO else r
    r = r[r != 0] if c in IPO else r
    lb = acorr_ljungbox(r, lags=[5, 10, 22], return_df=True)
    lb2 = acorr_ljungbox(r ** 2, lags=[5, 22], return_df=True)
    z = ((r - r.mean()) / r.std()).values
    b = bds(z, max_dim=3)
    rows.append({"Variabel": c, "n": len(r),
                 "LB(5) p": lb.loc[5, "lb_pvalue"], "LB(10) p": lb.loc[10, "lb_pvalue"], "LB(22) p": lb.loc[22, "lb_pvalue"],
                 "LB²(5) p": lb2.loc[5, "lb_pvalue"], "LB²(22) p": lb2.loc[22, "lb_pvalue"],
                 "ARCH-LM(5) p": het_arch(r, nlags=5)[1],
                 "BDS m=2 p": b[1][0], "BDS m=3 p": b[1][1],
                 "Runs p": runstest_1samp((r > 0).astype(int).values, cutoff=0.5)[1],
                 "JB p": stats.jarque_bera(r).pvalue})
wn = pd.DataFrame(rows).set_index("Variabel")
wn["White noise (LB10)?"] = np.where(wn["LB(10) p"] > 0.05, "Ya", "Tidak")
savetab(wn.round(4), "T06_white_noise_arch_bds")
display(wn.round(4))

_log('4.1 Variance Ratio test per horizon (hipotesis *random walk*)')
# %% [markdown]
# ### 4.1 Variance Ratio test per horizon (hipotesis *random walk*)
# VR(q) = Var(r_t + … + r_{t−q+1}) / (q·Var(r_t)). VR < 1 → *mean reversion*, VR > 1 → *momentum*. Statistik robust terhadap heteroskedastisitas.

# %%
vr_rows = []
for c in DOM:
    s = logp_td[c].dropna()
    for q in [2] + HORIZONS[1:]:
        if len(s) < 3 * q:
            continue
        v = VarianceRatio(s, lags=q, trend="c", debiased=True, robust=True, overlap=True)
        vr_rows.append({"Variabel": c, "q": q, "VR": v.vr, "z": v.stat, "p": v.pvalue})
vr = pd.DataFrame(vr_rows)
savetab(vr.round(4), "T07_variance_ratio", index=False)
vr_piv = vr.pivot(index="Variabel", columns="q", values="VR").reindex(DOM)
vr_p = vr.pivot(index="Variabel", columns="q", values="p").reindex(DOM)
fig, ax = plt.subplots(figsize=(10, 6))
annot = vr_piv.round(2).astype(str) + np.where(vr_p < 0.05, "*", "")
sns.heatmap(vr_piv, annot=annot, fmt="", cmap="RdBu_r", center=1, ax=ax, cbar_kws={"label": "VR(q)"})
ax.set_title("Variance Ratio per horizon q (* = tolak random walk, α=5%)"); ax.set_xlabel("q (hari bursa)")
fig.tight_layout(); save(fig, "T1_variance_ratio", FIGR); plt.show()
display(vr[vr["Variabel"] == "IHSG"].round(4))

_log('4.2 Uji kausalitas Granger (Wald dengan kovarians HAC)')
# %% [markdown]
# ### 4.2 Uji kausalitas Granger (Wald dengan kovarians HAC)
# Model: r^IHSG_t = c + Σ a_i r^IHSG_{t−i} + Σ b_i x_{t−i} + e_t, H0: b_1 = … = b_p = 0. Arah balik juga diuji untuk sentimen
# (apakah berita *mengikuti* pasar).

# %%
def granger_hac(y, x, p):
    d = pd.concat({"y": y, "x": x}, axis=1).dropna()
    X = pd.concat({**{f"y{i}": d["y"].shift(i) for i in range(1, p + 1)},
                   **{f"x{i}": d["x"].shift(i) for i in range(1, p + 1)}}, axis=1)
    X = sm.add_constant(X); D = pd.concat([d["y"], X], axis=1).dropna()
    res = sm.OLS(D["y"], D.drop(columns="y")).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    R = np.zeros((p, D.shape[1] - 1)); cols = list(D.columns[1:])
    for i in range(p):
        R[i, cols.index(f"x{i + 1}")] = 1
    w = res.wald_test(R, scalar=True)
    return float(w.pvalue), float(sum(res.params[f"x{i}"] for i in range(1, p + 1)))

S_td = sent.reindex(TD)
cands = ({f"sent_{e}": S_td[f"sent_{e}"] for e in SENT_ENT} |
         {c: S_td[c] for c in ["sent_AGG_EMITEN", "sent_AGG_MAKRO", "sent_MARKET_ema5"]} |
         {f"nv_{e}": S_td[f"nv_{e}"] for e in ["MARKET", "USD_IDR", "WTI_OIL", "US10Y"]} |
         {f"lr_{c}": r_td[f"lr_{c}"] for c in MACRO + EMITEN})
y_ihsg = r_td["lr_IHSG"]
gr = []
for name, x in cands.items():
    p1, s1 = granger_hac(y_ihsg, x, 1); p5, s5 = granger_hac(y_ihsg, x, 5)
    row = {"Variabel X": name, "Modalitas": ("Sentimen" if name.startswith(("sent_", "nv_")) else
                                             "Makro" if name[3:] in MACRO else "Harga"),
           "X→IHSG p(lag1)": p1, "jumlah koef lag1": s1, "X→IHSG p(lag1..5)": p5, "jumlah koef lag1..5": s5}
    if row["Modalitas"] == "Sentimen":
        row["IHSG→X p(lag1..5)"] = granger_hac(x, y_ihsg, 5)[0]
    gr.append(row)
gr = pd.DataFrame(gr)
savetab(gr.round(4), "T08_granger_hac", index=False)
print("Hasil Granger lengkap (semua variabel), diurutkan menurut p lag 1..5:")
display(gr.sort_values("X→IHSG p(lag1..5)").round(4))
print("Jumlah variabel yang Granger-cause IHSG (lag1, α=5%) per modalitas:")
print(gr.assign(sig=gr["X→IHSG p(lag1)"] < 0.05).groupby("Modalitas")["sig"].agg(["sum", "count"]).to_string())
sg = gr[gr["Modalitas"] == "Sentimen"]
print(f"Sentimen: X→IHSG signifikan {int((sg['X→IHSG p(lag1..5)'] < .05).sum())}/{len(sg)}, "
      f"IHSG→sentimen signifikan {int((sg['IHSG→X p(lag1..5)'] < .05).sum())}/{len(sg)}")

_log('4.3 Event study: sentimen ekstrem → abnormal return')
# %% [markdown]
# ### 4.3 Event study: sentimen ekstrem → abnormal return
# Hari dengan sentimen pasar (MARKET) di desil teratas/terbawah (hanya hari ber-berita). *Abnormal return* = return − rata-rata
# return; CAR diuji dengan t-test HAC. Untuk emiten: berita emiten dengan |skor| > 0.3, *abnormal return* dari market model.

# %%
def car_test(ar, ev_idx, a, b):
    ar = ar.dropna(); pos = ar.index.get_indexer(ev_idx); pos = pos[(pos >= 0) & (pos + b < len(ar))]
    car = np.array([ar.iloc[p + a:p + b + 1].sum() for p in pos])
    if len(car) < 5:
        return np.nan, np.nan, len(car)
    res = sm.OLS(car, np.ones(len(car))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, b - a)})
    return car.mean() * 100, res.pvalues[0], len(car)

WIN = [(0, 0), (1, 1), (1, 5), (1, 22)]
ar_m = y_ihsg - y_ihsg.mean()
sM = S_td["sent_MARKET"].where(N_NEWS.reindex(TD)["n_MARKET"] > 0).dropna()
ev = {"MARKET positif (desil 10)": sM.index[sM >= sM.quantile(.9)],
      "MARKET negatif (desil 1)":  sM.index[sM <= sM.quantile(.1)]}
for e in ["WTI_OIL", "USD_IDR", "US10Y", "VIX", "GOLD", "DXY"]:
    s_ = S_td[f"sent_{e}"].where(N_NEWS.reindex(TD)[f"n_{e}"] > 0).dropna()
    ev[f"{e} positif (desil 10)"] = s_.index[s_ >= s_.quantile(.9)]
    ev[f"{e} negatif (desil 1)"] = s_.index[s_ <= s_.quantile(.1)]
es_rows = []
for name, idx in ev.items():
    row = {"Event": name, "n": len(idx)}
    for a, b in WIN:
        m_, p_, _ = car_test(ar_m, idx, a, b)
        row[f"CAR[{a},{b}] (%)"] = m_; row[f"p[{a},{b}]"] = p_
    es_rows.append(row)
for e in EMITEN:                                                # market model per emiten
    ri = r_td[f"lr_{e}"]; ok = px.loc[TD, e].notna() & (ri != 0 if e in IPO else True)
    d = pd.concat([ri[ok], y_ihsg[ok]], axis=1).dropna()
    beta = sm.OLS(d.iloc[:, 0], sm.add_constant(d.iloc[:, 1])).fit().params
    ar_i = ri - (beta.iloc[0] + beta.iloc[1] * y_ihsg)
    s_ = S_td[f"sent_{e}"].where(N_NEWS.reindex(TD)[f"n_{e}"] > 0).dropna()
    for sign, idx in [("positif", s_.index[s_ > 0.3]), ("negatif", s_.index[s_ < -0.3])]:
        row = {"Event": f"{e} {sign} (|s|>0.3)", "n": len(idx)}
        for a, b in WIN:
            m_, p_, _ = car_test(ar_i, idx, a, b)
            row[f"CAR[{a},{b}] (%)"] = m_; row[f"p[{a},{b}]"] = p_
        es_rows.append(row)
event = pd.DataFrame(es_rows)
savetab(event.round(4), "T09_event_study_sentimen", index=False)
display(event.round(3))

_log('4.4 Kointegrasi Engle-Granger (log harga emiten vs log IHSG) dan stabilitas beta antar rezim')
# %% [markdown]
# ### 4.4 Kointegrasi Engle-Granger (log harga emiten vs log IHSG) dan stabilitas beta antar rezim
# Stabilitas beta: r_i = a + b·r_IHSG + b_Bear·D_Bear·r_IHSG + b_Cri·D_Cri·r_IHSG + e (rezim H+1), uji Wald b_Bear = b_Cri = 0 (HAC).

# %%
lab1 = REGIME["holdout"]["labels"]["lab1"].reindex(TD)
co_rows = []
for e in EMITEN:
    d = logp_td[["IHSG", e]].dropna()
    t_, p_, _ = coint(d[e], d["IHSG"], trend="c")
    ri = r_td[f"lr_{e}"]; ok = px.loc[TD, e].notna() & ((ri != 0) if e in IPO else True)
    D = pd.DataFrame({"y": ri, "m": y_ihsg, "lab": lab1})[ok].dropna()
    X = pd.DataFrame({"const": 1.0, "m": D["m"], "m_bear": D["m"] * (D["lab"] == "Bearish"),
                      "m_cri": D["m"] * (D["lab"] == "Crisis")})
    res = sm.OLS(D["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    w = res.wald_test(np.array([[0, 0, 1, 0], [0, 0, 0, 1]]), scalar=True)
    r2 = sm.OLS(D["y"], sm.add_constant(D["m"])).fit().rsquared
    co_rows.append({"Emiten": e, "Sektor": GROUP_OF[e], "EG stat": t_, "EG p": p_,
                    "Kointegrasi?": "Ya" if p_ < 0.05 else "Tidak",
                    "β Bullish": res.params["m"], "β Bearish": res.params["m"] + res.params["m_bear"],
                    "β Crisis": res.params["m"] + res.params["m_cri"], "Wald p (β sama)": float(w.pvalue),
                    "R² thd IHSG": r2})
coint_beta = pd.DataFrame(co_rows).set_index("Emiten")
savetab(coint_beta.round(4), "T10_kointegrasi_beta_rezim")
display(coint_beta.round(3))
fig, ax = plt.subplots(figsize=(12, 4))
coint_beta[["β Bullish", "β Bearish", "β Crisis"]].plot(kind="bar", color=[REG_COL[r] for r in REG], ax=ax, width=0.8)
ax.axhline(1, color="k", lw=0.7); ax.set_title("Beta emiten terhadap IHSG per rezim (H+1)"); ax.tick_params(axis="x", rotation=0)
fig.tight_layout(); save(fig, "T2_beta_per_rezim", FIGR); plt.show()


_log('5. Kerangka Pemodelan: modalitas fitur, skenario, jendela prediksi, metrik, dan benchmark')
# %% [markdown]
# ## 5. Kerangka Pemodelan: modalitas fitur, skenario, jendela prediksi, metrik, dan benchmark
# ### 5.1 Matriks fitur per modalitas dan skenario ablasi (Tabel 3.12)

# %%
cal = pd.DataFrame({"day_of_week": px.index.day_of_week, "month": px.index.month,
                    "is_trading_day": px["is_trading_day"]}, index=px.index)
flags = px[[f"listed_{c}" for c in IPO]]
BASEF = pd.concat([lr, flags, sent, tech, cal], axis=1, sort=True)
REG_PROB = [f"rg{H}_{r}" for H in HORIZONS for r in REG]           # probabilitas forward-filter
REG_OH = [f"rgd{H}_{r}" for H in HORIZONS for r in REG]            # dummy one-hot (BAB III 3.6)
REG_COLS = {"onehot": REG_OH, "prob": REG_PROB, "both": REG_OH + REG_PROB}[REGIME_FEAT]
first_ok = max(BASEF.dropna().index.min(), REGIME["holdout"]["probs"].dropna().index.min())
BASEF = BASEF.loc[first_ok:END]
assert BASEF.isna().sum().sum() == 0
dates = BASEF.index
td = BASEF["is_trading_day"].values.astype(bool)
y_all = BASEF["lr_IHSG"].values                       # target = log-return IHSG
KNOWN = ["day_of_week", "month", "is_trading_day"]
KN_CARD = [7, 13, 2]
MODALITIES = {
    "Harga":    [f"lr_{c}" for c in DOM] + [f"listed_{c}" for c in IPO],
    "Makro":    [f"lr_{c}" for c in MACRO],
    "Teknikal": list(tech.columns),
    "Sentimen": list(sent.columns),
    "Rezim":    REG_COLS,
}
TXT_COLS = []
if TEXT_AVAILABLE:                                     # kolom modalitas Teks (nilai PCA dihitung per split)
    TXT_COLS = ([f"txt_{s_}_{j}" for s_ in TXT_SRC for j in range(TEXT_DIM_SRC)] + [f"hnt_{s_}" for s_ in TXT_SRC] +
                [f"txte_{e}_{j}" for e in SENT_ENT for j in range(TEXT_DIM_ENT)] + [f"hnte_{e}" for e in SENT_ENT])
    MODALITIES["Teks"] = TXT_COLS
NO_SCALE = ([f"listed_{c}" for c in IPO] + REG_COLS + [f"hn_{e}" for e in SENT_ENT] +
            [c for c in TXT_COLS if c.startswith("hnt")])
SCENARIOS = {                                          # Tabel 3.12 (+2 skenario pelengkap untuk memisahkan kontribusi)
    "S1_Baseline":     ["Harga"],
    "S2_Fundamental":  ["Harga", "Makro"],
    "S3a_Fund+Sent":   ["Harga", "Makro", "Sentimen"],
    "S3b_Fund+Tek":    ["Harga", "Makro", "Teknikal"],
    "S3_Multimodal":   ["Harga", "Makro", "Sentimen", "Teknikal"],
    "S4_Full+Rezim":   ["Harga", "Makro", "Sentimen", "Teknikal", "Rezim"],
}
if TEXT_AVAILABLE:
    SCENARIOS["S3c_Fund+Teks"] = ["Harga", "Makro", "Teks"]
    SCENARIOS["S5_Full+Teks"] = SCENARIOS["S4_Full+Rezim"] + ["Teks"]
MAIN_SCN = "S5_Full+Teks" if TEXT_AVAILABLE else "S4_Full+Rezim"     # skenario untuk perbandingan fusion
MAIN_MODS = SCENARIOS[MAIN_SCN]
TARGETS = {c: BASEF[f"lr_{c}"].values for c in DOM}
LISTED = {c: (px.loc[dates, c].notna().values if c in IPO else np.ones(len(dates), bool)) for c in DOM}
_fut = pd.bdate_range(dates[-1] + pd.offsets.BDay(1), periods=H_MAX)
KN_ALL = np.vstack([BASEF[KNOWN].values.astype(int), np.c_[_fut.day_of_week, _fut.month, np.ones(H_MAX, dtype=int)]])

print(f"Dataset model: {len(dates):,} hari kerja ({td.sum():,} hari bursa) | {dates[0].date()} s.d. {dates[-1].date()}")
print(pd.Series({m: len(c) for m, c in MODALITIES.items()}, name="jumlah variabel").to_string())

def regime_frame(key):
    P = REGIME[key]["probs"].reindex(dates).ffill().fillna(1 / 3)
    D = pd.DataFrame({f"rgd{H}_{r}": (REGIME[key]["labels"][f"lab{H}"].reindex(dates).ffill() == r).astype(float)
                      for H in HORIZONS for r in REG}, index=dates)
    return pd.concat([D, P], axis=1)[REG_COLS]

_TXT_CACHE = {}
def text_frame(key):
    """PCA embedding teks (per sumber & per entitas) di-fit hanya pada hari ber-berita <= train_end split `key`."""
    if key in _TXT_CACHE:
        return _TXT_CACHE[key]
    from sklearn.decomposition import PCA
    tidx = pd.DatetimeIndex(TXT["dates"].astype("datetime64[ns]"))
    tr = tidx <= pd.Timestamp(SPLITS[key]["train_end"])
    out = {}
    for s_ in TXT_SRC:
        E, n = TXT[f"src_{s_}"].astype(np.float32), TXT[f"n_{s_}"]
        fit = tr & (n > 0)
        pca = PCA(TEXT_DIM_SRC, random_state=SEED).fit(E[fit])
        Z = pca.transform(E) * (n > 0)[:, None]
        for j in range(TEXT_DIM_SRC):
            out[f"txt_{s_}_{j}"] = Z[:, j]
        out[f"hnt_{s_}"] = (n > 0).astype(float)
    Ent, nE = TXT["ent"].astype(np.float32), TXT["n_ent"]
    fit = tr[:, None] & (nE > 0)
    pca = PCA(TEXT_DIM_ENT, random_state=SEED).fit(Ent[fit])
    for i, e in enumerate(SENT_ENT):
        Z = pca.transform(Ent[:, i]) * (nE[:, i] > 0)[:, None]
        for j in range(TEXT_DIM_ENT):
            out[f"txte_{e}_{j}"] = Z[:, j]
        out[f"hnte_{e}"] = (nE[:, i] > 0).astype(float)
    _TXT_CACHE[key] = pd.DataFrame(out, index=tidx).reindex(dates).fillna(0.0)
    return _TXT_CACHE[key]

def fold_matrix(key, mods, scaler=MAIN_SCALER, clip=CLIP):
    """Matriks fitur terskala; scaler (RobustScaler/StandardScaler, Tabel 3.5) di-fit hanya pada data <= train_end split `key`."""
    from sklearn.preprocessing import RobustScaler, StandardScaler
    cols = sum((MODALITIES[m] for m in mods), [])
    D = BASEF.copy()
    if "Rezim" in mods:
        D = D.join(regime_frame(key))
    if "Teks" in mods:
        D = D.join(text_frame(key))
    D = D[cols]
    sc_cols = [c for c in cols if c not in NO_SCALE]
    tr = dates <= pd.Timestamp(SPLITS[key]["train_end"])
    X = D.values.astype(np.float64)
    if sc_cols:
        j = [cols.index(c) for c in sc_cols]
        sc = (RobustScaler() if scaler == "robust" else StandardScaler()).fit(X[tr][:, j])
        X[:, j] = sc.transform(X[:, j])
        if clip is not None:
            X[:, j] = np.clip(X[:, j], -clip, clip)
    var_mod = np.array(sum(([i] * len(MODALITIES[m]) for i, m in enumerate(mods)), []))
    return X.astype(np.float32), cols, var_mod

def target_scale(key, tgt, scaler=MAIN_SCALER):
    """Pusat & skala target: median/IQR (robust) atau mean/std (standard), dari data latih split `key`."""
    tr = (dates <= pd.Timestamp(SPLITS[key]["train_end"])) & td & LISTED[tgt]
    v = TARGETS[tgt][tr]
    fallback = len(v) < 60                              # emiten yang belum listing pada periode latih fold ini
    if fallback:
        v = TARGETS["IHSG"][(dates <= pd.Timestamp(SPLITS[key]["train_end"])) & td]
    if scaler == "robust":
        c, s = np.median(v), np.subtract(*np.percentile(v, [75, 25]))
    else:
        c, s = v.mean(), v.std()
    return (0.0 if fallback else c), (s if s > 0 else v.std())

# Simpan dataset gabungan (belum diskalakan) seperti versi lama: rezim & teks dari HMM/PCA split holdout (fit s.d. 2024)
_ds = pd.concat([BASEF[["lr_IHSG"]].rename(columns={"lr_IHSG": "target"}), BASEF, regime_frame("holdout")] +
                ([text_frame("holdout")] if TEXT_AVAILABLE else []), axis=1)
_ds.index.name = "Date"; _ds.to_csv(OUT / "dataset_preprocessed.csv")
print(f"dataset_preprocessed.csv: {_ds.shape[0]:,} baris × {_ds.shape[1]} kolom (rezim: {REGIME_FEAT}, teknikal: {TECH_FORM})")

_log('5.2 Titik asal prediksi, metrik evaluasi, dan penggabungan out-of-sample')
# %% [markdown]
# ### 5.2 Titik asal prediksi, metrik evaluasi, dan penggabungan out-of-sample
# * **Metrik lintasan** (seperti versi sebelumnya): RMSE, MAE, R², Theil U2 (pembanding = *random walk*, return 0), DirAcc harian,
#   dan **R²_OS** Campbell-Thompson (pembanding = rata-rata historis).
# * **Metrik kumulatif** (tambahan, lebih bermakna ekonomi): return kumulatif t+1..t+H — RMSE, Theil U, DirAcc, *Information Coefficient*.
# * **OOS validasi gabungan**: dari tiap fold diambil origin sampai awal validasi fold berikutnya, sehingga terbentuk satu deret
#   out-of-sample 2020–2024 tanpa duplikasi. Kebenaran (*truth*) boleh melewati `val_end` (tetap ≤ 31-12-2024) agar horizon panjang
#   punya cukup origin; holdout 2025–2026 tidak pernah disentuh.

# %%
def make_windows(start, end, truth_end=None, tgt="IHSG"):
    i0, i1 = dates.get_loc(pd.Timestamp(start)), dates.get_loc(pd.Timestamp(end))
    iT = dates.get_loc(pd.Timestamp(truth_end)) if truth_end is not None else i1
    origins = np.arange(i0 - 1, i1)
    Y = np.full((len(origins), H_MAX), np.nan); Mk = np.zeros((len(origins), H_MAX), dtype=bool)
    yv, ok = TARGETS[tgt], td & LISTED[tgt]
    for r, o in enumerate(origins):
        a, b = o + 1, min(o + 1 + H_MAX, iT + 1)
        Y[r, :b - a] = yv[a:b]; Mk[r, :b - a] = ok[a:b]
    return origins, Y, Mk

def pred_windows(key, tgt="IHSG", full_truth=True):
    s = SPLITS[key]
    te = (END if key == "holdout" else TUNE_END) if full_truth else None
    return make_windows(s["pred_start"], s["pred_end"], te, tgt)

def evaluate(P, Y, M, horizons=HORIZONS, P_bench=None):
    rows = []
    for H in horizons:
        ok = ~np.isnan(Y[:, H - 1])
        if ok.sum() == 0:
            continue
        mk = M[ok, :H]; p, t = P[ok, :H][mk], Y[ok, :H][mk]; e = p - t
        rmse = np.sqrt(np.mean(e ** 2))
        v = mk.any(1)                                               # origin yang jendelanya memuat >= 1 hari bursa
        C = np.where(mk, Y[ok, :H], 0).sum(1)[v]; Ch = np.where(mk, P[ok, :H], 0).sum(1)[v]
        no_dir = np.all(p == 0)                                     # RW tidak memberi arah
        row = {"H": H, "n_origin": int(ok.sum()), "RMSE": rmse, "MAE": np.mean(np.abs(e)),
               "R2": 1 - np.sum(e ** 2) / np.sum((t - t.mean()) ** 2),
               "TheilU2": rmse / np.sqrt(np.mean(t ** 2)), "DirAcc": np.nan if no_dir else np.mean(np.sign(p) == np.sign(t)) * 100,
               "RMSE_cum": np.sqrt(np.mean((Ch - C) ** 2)), "TheilU_cum": np.sqrt(np.mean((Ch - C) ** 2) / np.mean(C ** 2)),
               "DirAcc_cum": np.nan if no_dir else np.mean(np.sign(Ch) == np.sign(C)) * 100,
               "IC_cum": stats.spearmanr(Ch, C)[0] if np.std(Ch) > 0 else np.nan}
        if P_bench is not None:
            pb = P_bench[ok, :H][mk]
            row["R2_OS_HM"] = 1 - np.sum(e ** 2) / np.sum((pb - t) ** 2)
        rows.append(row)
    return pd.DataFrame(rows)

PRED_DIR = RES / "pred"; PRED_DIR.mkdir(exist_ok=True)
def pred_path(model, key, tgt="IHSG"):
    return PRED_DIR / f"{model}__{tgt}__{key}.npz"
def save_pred(model, key, out, tgt="IHSG"):
    np.savez_compressed(pred_path(model, key, tgt), **{k: v for k, v in out.items() if isinstance(v, np.ndarray)})
def load_pred(model, key, tgt="IHSG"):
    z = np.load(pred_path(model, key, tgt), allow_pickle=True)
    return {k: z[k] for k in z.files}
def has_pred(model, key, tgt="IHSG"):
    return pred_path(model, key, tgt).exists()

def assemble(model, keys=None, tgt="IHSG", fields=("P", "Q10", "Q90")):
    """Gabungkan prediksi OOS validasi seluruh fold tanpa duplikasi origin."""
    keys = keys or FOLDS_USED
    parts = []
    for i, k in enumerate(keys):
        z = load_pred(model, k, tgt); o = z["origins"]
        keep = np.ones(len(o), bool)
        if i < len(keys) - 1:
            keep = o < dates.get_loc(SPLITS[keys[i + 1]]["pred_start"]) - 1
        parts.append({f: z[f][keep] for f in z if f in fields + ("origins",) and f in z})
    out = {f: np.concatenate([p[f] for p in parts]) for f in parts[0]}
    o, Y, Mk = make_windows(dates[out["origins"][0] + 1], dates[out["origins"][-1] + 1], TUNE_END, tgt)
    assert (o == out["origins"]).all()
    out["Y"], out["M"] = Y, Mk
    return out

def get_eval_set(model, split, tgt="IHSG"):
    """split = 'val' (OOS gabungan 2020-2024) atau 'holdout'."""
    if split == "val":
        return assemble(model, tgt=tgt)
    z = load_pred(model, "holdout", tgt)
    o, Y, Mk = pred_windows("holdout", tgt)
    z["Y"], z["M"] = Y, Mk
    return z

_log('5.3 Benchmark: Random Walk, Historical Mean, ARIMA')
# %% [markdown]
# ### 5.3 Benchmark: Random Walk, Historical Mean, ARIMA
# * **RW** – return 0 (harga besok = harga hari ini), pembanding Theil U2 dan uji Clark-West.
# * **HM** – rata-rata historis *expanding* sampai origin (benchmark Campbell-Thompson / Goyal-Welch).
# * **ARIMA** – kode versi sebelumnya (grid p,q ∈ {0..3}, AIC), dilatih ulang per split.

# %%
from statsmodels.tsa.arima.model import ARIMA
warnings.filterwarnings("ignore", module="statsmodels")
ALL_KEYS = FOLDS_USED + ["holdout"]

def hm_forecast(origins, tgt="IHSG"):
    yv, ok = TARGETS[tgt], td & LISTED[tgt]
    cs = np.cumsum(np.where(ok, yv, 0)); cn = np.cumsum(ok)
    m = cs[origins] / np.maximum(cn[origins], 1)
    return np.repeat(m[:, None], H_MAX, 1)

for key in ALL_KEYS:
    o, Y, Mk = pred_windows(key)
    for name, P in [("RW", np.zeros((len(o), H_MAX))), ("HM", hm_forecast(o))]:
        if not has_pred(name, key):
            save_pred(name, key, {"P": P, "Q10": P, "Q90": P, "origins": o})

def select_arima(y_train):
    best = None
    for p, q in itertools.product(range(4), range(4)):
        try:
            r = ARIMA(y_train, order=(p, 0, q), trend="c").fit()
        except Exception:
            continue
        if best is None or r.aic < best[1]:
            best = ((p, 0, q), r.aic, r.bic, r)
    return best

t0 = time.time(); ar_rows = []
for key in ALL_KEYS:
    o, _, _ = pred_windows(key)
    if has_pred("ARIMA", key):
        continue
    fit_end = dates.get_loc(SPLITS[key]["es_end"])
    order, aic, bic, res = select_arima(y_all[: fit_end + 1])
    P = np.zeros((len(o), H_MAX))
    for r, oo in enumerate(o):
        P[r] = res.apply(y_all[: oo + 1]).forecast(H_MAX)
    save_pred("ARIMA", key, {"P": P, "Q10": P, "Q90": P, "origins": o, "order": np.array(order)})
    ar_rows.append({"split": key, "order": order, "AIC": aic, "BIC": bic})
    print(f"ARIMA split {key}: ordo {order} AIC={aic:.1f} ({time.time() - t0:.0f} dtk)")
if ar_rows:
    pd.DataFrame(ar_rows).to_csv(TAB / "T11_arima_ordo.csv", index=False)


_log('6. Temporal Fusion Transformer Multimodal: 5 Strategi Fusion')
# %% [markdown]
# ## 6. Temporal Fusion Transformer Multimodal: 5 Strategi Fusion
# Pada versi sebelumnya seluruh fitur (harga, makro, teknikal, sentimen, rezim) digabung di level input (**early fusion**) lalu masuk ke
# satu VSN. Akibatnya interaksi antarmodalitas hanya terjadi lewat penjumlahan berbobot VSN; *attention* TFT hanya bekerja
# **antar waktu** pada representasi yang sudah tercampur, tidak pernah **antar modalitas**. Di bawah ini kelima strategi fusion
# memakai inti TFT yang sama (LSTM encoder-decoder, static enrichment, masked interpretable multi-head attention, quantile head)
# sehingga perbedaannya terisolasi pada **di mana dan bagaimana modalitas digabung**:
#
# | Strategi | Titik penggabungan | Mekanisme |
# |---|---|---|
# | **EF** – Early Fusion | input | semua variabel → satu VSN (skema lama) |
# | **IF** – Intermediate Fusion | representasi tersembunyi | VSN + LSTM encoder **per modalitas** → konkatenasi → GRN proyeksi |
# | **LF** – Late Fusion | keluaran/keputusan | satu TFT utuh **per modalitas** (dilatih independen) → kombinasi kuantil berbobot invers-MSE (Bates-Granger) pada set early stopping |
# | **CMA** – Cross-Modal Attention | representasi tersembunyi | VSN per modalitas → modalitas **Teks** menjadi *query* (Q), kelima modalitas lain menjadi *key*/*value* (K, V), kausal: hanya ke waktu ≤ t → Gate + GRN |
# | **WF** – Weighted Fusion | representasi tersembunyi | VSN per modalitas → bobot modalitas dinamis α_m(t) = softmax(GRN(·)) → Σ α_m·x_m (bobot dapat dibaca per rezim) |

# %%
import torch, torch.nn as nn, torch.nn.functional as F
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    _free, _tot = torch.cuda.mem_get_info()
    print(f"GPU dipakai: {torch.cuda.get_device_name(0)} | VRAM bebas {_free / 1e9:.1f} / {_tot / 1e9:.1f} GB "
          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'semua')})")
torch.set_num_threads(max(1, os.cpu_count() or 1))
QUANTILES = [0.1, 0.5, 0.9]
Q_T = torch.tensor(QUANTILES)
H_IDX = [H - 1 for H in HORIZONS]

class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__(); self.fc = nn.Linear(d_in, 2 * d_out)
    def forward(self, x):
        a, b = self.fc(x).chunk(2, dim=-1); return a * torch.sigmoid(b)

class GRN(nn.Module):
    """Gated Residual Network: GELU + LayerNorm (Tabel 3.11)."""
    def __init__(self, d_in, d_hid, d_out, dropout, d_ctx=None):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ctx = nn.Linear(d_ctx, d_hid, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hid, d_hid); self.drop = nn.Dropout(dropout)
        self.glu = GLU(d_hid, d_out); self.norm = nn.LayerNorm(d_out)
    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            c = self.ctx(c)
            while c.dim() < h.dim():
                c = c.unsqueeze(1)
            h = h + c
        h = self.drop(self.fc2(F.gelu(h)))
        return self.norm(self.skip(x) + self.glu(h))

class VSN(nn.Module):
    """Variable Selection Network: bobot softmax per variabel + GRN per variabel (tervektorisasi)."""
    def __init__(self, n_vars, d, dropout, d_ctx):
        super().__init__()
        self.sel = GRN(n_vars * d, d, n_vars, dropout, d_ctx)
        k = 1 / math.sqrt(d); p = lambda *s: nn.Parameter(torch.empty(*s).uniform_(-k, k))
        self.W1, self.b1 = p(n_vars, d, d), p(n_vars, d)
        self.W2, self.b2 = p(n_vars, d, d), p(n_vars, d)
        self.Wg, self.bg = p(n_vars, d, 2 * d), p(n_vars, 2 * d)
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(d)
    def forward(self, e, c):                                   # e: [B, T, V, d]
        w = torch.softmax(self.sel(e.flatten(-2), c), dim=-1)
        h = F.gelu(torch.einsum("btvd,vde->btve", e, self.W1) + self.b1)
        h = self.drop(torch.einsum("btvd,vde->btve", h, self.W2) + self.b2)
        a, b = (torch.einsum("btvd,vde->btve", h, self.Wg) + self.bg).chunk(2, dim=-1)
        h = self.norm(e + a * torch.sigmoid(b))
        return (w.unsqueeze(-1) * h).sum(-2), w

class InterpretableMHA(nn.Module):
    """Interpretable multi-head attention: Q,K per head, V dibagi bersama, bobot dirata-rata antar head."""
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.dk = max(1, d // n_heads)
        self.q = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(n_heads)])
        self.k = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(n_heads)])
        self.v = nn.Linear(d, self.dk); self.out = nn.Linear(self.dk, d); self.drop = nn.Dropout(dropout)
    def forward(self, q, k, v, mask):
        vs = self.v(v); heads, attns = [], []
        for Wq, Wk in zip(self.q, self.k):
            s = Wq(q) @ Wk(k).transpose(1, 2) / math.sqrt(self.dk)
            a = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
            attns.append(a); heads.append(self.drop(a) @ vs)
        return self.out(torch.stack(heads).mean(0)), torch.stack(attns).mean(0)

class GateAddNorm(nn.Module):
    def __init__(self, d, dropout):
        super().__init__(); self.drop = nn.Dropout(dropout); self.glu = GLU(d, d); self.norm = nn.LayerNorm(d)
    def forward(self, x, skip):
        return self.norm(skip + self.glu(self.drop(x)))

class TFTCore(nn.Module):
    """Inti TFT: static covariate encoder, VSN masa depan, RNN encoder-decoder (LSTM/BiLSTM/GRU/BiGRU), static enrichment,
    masked interpretable multi-head attention, quantile head. Dipecah menjadi encode → decode → attend agar strategi fusion
    bisa menyisipkan beberapa aliran (stream) modalitas ke dalam attention TFT."""
    def __init__(self, n_past, d, heads, dropout, rnn="LSTM", bi=False, layers=1, n_series=1):
        super().__init__()
        self.rnn_type, self.bi, self.layers, self.n_past, self.d = rnn, bi, layers, n_past, d
        self.static = nn.Embedding(n_series, d)                  # static covariate: ID deret (IHSG / emiten)
        self.cs, self.ce, self.ch, self.cc = [GRN(d, d, d, dropout) for _ in range(4)]
        self.kn_emb = nn.ModuleList([nn.Embedding(c, d) for c in KN_CARD])
        if n_past:
            self.past_w = nn.Parameter(torch.randn(n_past, d) * 0.02); self.past_b = nn.Parameter(torch.zeros(n_past, d))
            self.vsn_past = VSN(n_past + len(KNOWN), d, dropout, d)
        self.vsn_fut = VSN(len(KNOWN), d, dropout, d)
        self.enc, self.dec = make_rnn(rnn, bi, d, layers, dropout), make_rnn(rnn, bi, d, layers, dropout)
        self.rnn_proj = nn.Linear(2 * d, d) if bi else nn.Identity()
        self.gate_rnn = GateAddNorm(d, dropout)
        self.enrich = GRN(d, d, d, dropout, d_ctx=d)
        self.attn = InterpretableMHA(d, heads, dropout); self.gate_attn = GateAddNorm(d, dropout)
        self.pos_ff = GRN(d, d, d, dropout); self.gate_out = GateAddNorm(d, dropout)
        self.head = nn.Linear(d, len(QUANTILES))

    def contexts(self, sid):
        s = self.static(sid); return self.cs(s), self.ce(s), self.ch(s), self.cc(s)
    def known(self, k):
        return torch.stack([emb(k[..., i]) for i, emb in enumerate(self.kn_emb)], dim=2)
    def init_state(self, ctx):
        n_state = self.layers * (2 if self.bi else 1)
        h0 = ctx[2].unsqueeze(0).repeat(n_state, 1, 1).contiguous()
        return (h0, ctx[3].unsqueeze(0).repeat(n_state, 1, 1).contiguous()) if self.rnn_type == "LSTM" else h0
    def select_past(self, xp, kp, ctx):
        e = torch.cat([xp.unsqueeze(-1) * self.past_w + self.past_b, self.known(kp)], dim=2)
        return self.vsn_past(e, ctx[0])
    def encode(self, x_p, ctx):
        return run_rnn(self.enc, x_p, self.init_state(ctx))
    def attend(self, past_tok, past_skip, x_f, state, ctx):
        """past_tok/past_skip: [B,P,d] token masa lalu (P = L, atau K·L untuk multi-stream); decoder meng-attend ke semuanya."""
        dec_out, _ = run_rnn(self.dec, x_f, state)
        P, H = past_tok.shape[1], x_f.shape[1]
        temporal = self.gate_rnn(self.rnn_proj(torch.cat([past_tok, dec_out], 1)), torch.cat([past_skip, x_f], 1))
        enriched = self.enrich(temporal, ctx[1])
        mask = torch.ones(H, P + H, dtype=torch.bool, device=x_f.device).triu(P + 1)   # decoder t hanya melihat <= t
        att, A = self.attn(enriched[:, P:], enriched, enriched, mask)
        x = self.gate_attn(att, enriched[:, P:])
        x = self.gate_out(self.pos_ff(x), temporal[:, P:])
        return self.head(x), A
    def forward(self, xp, kf, ctx, kp=None):
        w_past = None
        if self.n_past:                                           # xp mentah [B,L,V] -> VSN sendiri
            xp, w_past = self.select_past(xp, kp, ctx)
        x_f, _ = self.vsn_fut(self.known(kf), ctx[0])
        enc_out, state = self.encode(xp, ctx)
        out, A = self.attend(enc_out, xp, x_f, state, ctx)
        return out, {"attn": A, "w_past": w_past}

def make_rnn(rnn, bi, d, layers, dropout):
    cell = nn.LSTM if rnn == "LSTM" else nn.GRU
    return cell(input_size=d, hidden_size=d, num_layers=layers, batch_first=True, bidirectional=bi,
                dropout=dropout if layers > 1 else 0.0)

def run_rnn(rnn, x, state):
    with torch.autocast(device_type=x.device.type, enabled=False):           # RNN dijalankan dalam float32
        state = tuple(z.float() for z in state) if isinstance(state, tuple) else state.float()
        return rnn(x.float(), state)

class TokenPool(nn.Module):
    """Multi-head attention pooling atas token (entitas/sumber) dalam satu hari; query = konteks statis + kalender."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.query = GRN(d, d, d, dropout, d_ctx=d); self.mha = InterpretableMHA(d, heads, dropout)
        self.out = GateAddNorm(d, dropout); self.norm = nn.LayerNorm(d)
    def forward(self, tok, c_s, k_emb):                              # tok [B,L,N,d]
        B, L, N, d = tok.shape
        kv = self.norm(tok).reshape(B * L, N, d)
        q = self.query(k_emb, c_s).reshape(B * L, 1, d)
        a, A = self.mha(q, kv, kv, torch.zeros(1, N, dtype=torch.bool, device=tok.device))
        return self.out(a, kv.mean(1, keepdim=True)).reshape(B, L, d), A.reshape(B, L, N)

class SentimentEncoder(nn.Module):
    """Representasi vektor modalitas sentimen. Token entitas e pada hari t:
    tok_{e,t} = E_e + GRN([skor, jumlah berita, abnormal volume, has_news]_{e,t}); plus satu token agregat (sentimen agregat & EMA pasar).
    Token digabung dengan multi-head attention level entitas -> vektor sentimen s_t ∈ R^d; bobot β_{e,t} dapat dibaca."""
    def __init__(self, ent_idx, agg_idx, d, heads, dropout):
        super().__init__()
        self.register_buffer("ent_idx", torch.as_tensor(ent_idx)); self.register_buffer("agg_idx", torch.as_tensor(agg_idx))
        self.ent_emb = nn.Parameter(torch.randn(self.ent_idx.shape[0] + 1, d) * 0.02)
        self.val = GRN(self.ent_idx.shape[1], d, d, dropout); self.agg = GRN(len(agg_idx), d, d, dropout)
        self.pool = TokenPool(d, heads, dropout)
    def forward(self, xs, c_s, k_emb):
        tok = torch.cat([self.val(xs[..., self.ent_idx]), self.agg(xs[..., self.agg_idx]).unsqueeze(2)], 2) + self.ent_emb
        return self.pool(tok, c_s, k_emb)

class TextEncoder(nn.Module):
    """Representasi vektor modalitas Teks (embedding full_text). Token: satu per sumber (ID/EN) dan satu per entitas.
    Hari tanpa berita memakai token 'kosong' yang dipelajari. Digabung dengan multi-head attention -> vektor teks per hari."""
    def __init__(self, src_lay, ent_lay, d, heads, dropout):
        super().__init__()
        self.register_buffer("s_v", torch.as_tensor([v for v, _ in src_lay])); self.register_buffer("s_h", torch.as_tensor([h for _, h in src_lay]))
        self.register_buffer("e_v", torch.as_tensor([v for v, _ in ent_lay])); self.register_buffer("e_h", torch.as_tensor([h for _, h in ent_lay]))
        self.src = GRN(self.s_v.shape[1], d, d, dropout); self.ent = GRN(self.e_v.shape[1], d, d, dropout)
        self.null = nn.Parameter(torch.zeros(2, d))
        self.emb = nn.Parameter(torch.randn(len(src_lay) + len(ent_lay), d) * 0.02)
        self.pool = TokenPool(d, heads, dropout)
    def forward(self, xs, c_s, k_emb):
        hs, he = xs[..., self.s_h].unsqueeze(-1), xs[..., self.e_h].unsqueeze(-1)
        ts = hs * self.src(xs[..., self.s_v]) + (1 - hs) * self.null[0]
        te = he * self.ent(xs[..., self.e_v]) + (1 - he) * self.null[1]
        return self.pool(torch.cat([ts, te], 2) + self.emb, c_s, k_emb)

def special_encoder(name, mcols, d, heads, dropout):
    if name == "Sentimen":
        ent = [[mcols.index(f"{p}_{e}") for p in ("sent", "n", "nv", "hn")] for e in SENT_ENT]
        agg = [i for i, c in enumerate(mcols) if c.startswith(("sent_AGG", "sent_MARKET_ema"))]
        return SentimentEncoder(ent, agg, d, heads, dropout)
    if name == "Teks":
        src = [([mcols.index(f"txt_{s_}_{j}") for j in range(TEXT_DIM_SRC)], mcols.index(f"hnt_{s_}")) for s_ in TXT_SRC]
        ent = [([mcols.index(f"txte_{e}_{j}") for j in range(TEXT_DIM_ENT)], mcols.index(f"hnte_{e}")) for e in SENT_ENT]
        return TextEncoder(src, ent, d, heads, dropout)
    return None

class MultimodalTFT(nn.Module):
    def __init__(self, var_mod, mod_names, fusion, hidden, heads, dropout, rnn="LSTM", bi=False, layers=1, n_series=1, cols=None):
        super().__init__()
        self.fusion, self.mod_names, self.collect = fusion, list(mod_names), False
        self.var_mod = torch.as_tensor(var_mod)
        self.K, d = len(mod_names), hidden
        self.idx = [torch.where(self.var_mod == m)[0] for m in range(self.K)]
        V = len(var_mod)
        self.s_m = self.mod_names.index("Sentimen") if "Sentimen" in self.mod_names else -1
        SPECIAL = ("Sentimen", "Teks")                        # modalitas yang punya encoder vektor khusus (non-EF)
        self.spec = [m for m, n in enumerate(self.mod_names) if n in SPECIAL] if fusion != "EF" else []
        def mk_special():
            return nn.ModuleDict({str(m): special_encoder(self.mod_names[m], [cols[i] for i in self.idx[m].tolist()], d, heads, dropout)
                                  for m in self.spec})
        if fusion == "EF" or self.K == 1:
            self.fusion = "EF"
            self.core = TFTCore(V, d, heads, dropout, rnn, bi, layers, n_series)
            return
        if fusion == "LF":
            self.branches = nn.ModuleList([TFTCore(0 if m in self.spec else len(ix), d, heads, dropout, rnn, bi, layers, n_series)
                                           for m, ix in enumerate(self.idx)])
            self.enc_special = mk_special()
            self.register_buffer("lf_w", torch.full((self.K,), 1.0 / self.K))
            return
        self.core = TFTCore(0, d, heads, dropout, rnn, bi, layers, n_series)
        self.past_w = nn.Parameter(torch.randn(V, d) * 0.02); self.past_b = nn.Parameter(torch.zeros(V, d))
        # Kalender (known input) TIDAK dimasukkan ke VSN tiap modalitas: pada IF/CMA/WF kalender masuk sekali saja lewat decoder
        # (vsn_fut). Versi awal memasukkannya ke setiap aliran modalitas sehingga model overfit pada pola hari-dalam-minggu.
        self.vsn_m = nn.ModuleList([VSN(len(ix), d, dropout, d) if m not in self.spec else nn.Identity()
                                    for m, ix in enumerate(self.idx)])
        self.enc_special = mk_special()
        self.mod_emb = nn.Parameter(torch.randn(self.K, d) * 0.02)
        if fusion == "IF":                                   # encoder RNN per modalitas -> token (modalitas × waktu) di MHA TFT
            self.enc_m = nn.ModuleList([make_rnn(rnn, bi, d, layers, dropout) for _ in range(self.K)])
            self.proj_m = nn.ModuleList([nn.Linear(2 * d, d) if bi else nn.Identity() for _ in range(self.K)])
            self.state_mix = nn.Linear(self.K * d, d)
        elif fusion == "CMA":                                # Q = Teks; K = V = modalitas lain (Sentimen bila korpus teks tidak ada)
            self.q_m = self.mod_names.index(CMA_QUERY) if CMA_QUERY in self.mod_names else max(self.s_m, 0)
            self.xattn = InterpretableMHA(d, heads, dropout)
            self.xgate = GateAddNorm(d, dropout)
            self.fuse = GRN(d, d, d, dropout, d_ctx=d)
        elif fusion == "WF":
            self.wq = GRN(d, d, d, dropout, d_ctx=d)
            self.wattn = InterpretableMHA(d, heads, dropout)
            self.wgate = GateAddNorm(d, dropout)
        else:
            raise ValueError(fusion)

    def modality_vectors(self, xp, kp, c_s, core):
        """x_m [B,L,d] untuk tiap modalitas: VSN per modalitas, atau SentimentEncoder untuk sentimen."""
        e = xp.unsqueeze(-1) * self.past_w + self.past_b
        kz = torch.zeros(xp.shape[0], xp.shape[1], self.mod_emb.shape[1], device=xp.device, dtype=e.dtype)   # tanpa kalender
        xs, info = [], {"w_mod_vars": []}
        for m in range(self.K):
            if m in self.spec:
                x_m, beta = self.enc_special[str(m)](xp[..., self.idx[m]], c_s, kz)
                info[f"beta_{self.mod_names[m]}"] = beta
            else:
                x_m, w_m = self.vsn_m[m](e[:, :, self.idx[m]], c_s)
                info["w_mod_vars"].append(w_m)
            xs.append(x_m)
        return xs, info

    def forward(self, xp, kp, kf, sid):
        if self.fusion == "EF":
            return self.core(xp, kf, self.core.contexts(sid), kp)
        if self.fusion == "LF":
            outs, info = [], {}
            for m, br in enumerate(self.branches):
                ctx = br.contexts(sid)
                if m in self.spec:
                    x_s, beta = self.enc_special[str(m)](xp[..., self.idx[m]], ctx[0], br.known(kp).sum(2))
                    info[f"beta_{self.mod_names[m]}"] = beta
                    o, _ = br(x_s, kf, ctx)
                else:
                    o, _ = br(xp[..., self.idx[m]], kf, ctx, kp)
                outs.append(o)
            Qb = torch.stack(outs, 1)                                       # [B, K, H, 3]
            info["branch"] = Qb
            return (self.lf_w.view(1, -1, 1, 1) * Qb).sum(1), info
        core = self.core; ctx = core.contexts(sid); c_s = ctx[0]
        xs, info = self.modality_vectors(xp, kp, c_s, core)
        x_f, _ = core.vsn_fut(core.known(kf), c_s)
        B, L, d = xs[0].shape
        if self.fusion == "IF":
            toks, states = [], []
            for m in range(self.K):
                h, st = run_rnn(self.enc_m[m], xs[m], core.init_state(ctx))
                toks.append(self.proj_m[m](h) + self.mod_emb[m]); states.append(st)
            mix = lambda zs: self.state_mix(torch.cat(list(zs), -1))
            state = (tuple(mix(z) for z in zip(*states)) if isinstance(states[0], tuple) else mix(states)) 
            past_tok = torch.cat(toks, 1); past_skip = torch.cat(xs, 1)             # [B, K·L, d]
            # gate_rnn TFT memproyeksikan 2d->d untuk varian bidirectional; token IF sudah d -> lewati proyeksi
            out, A = self.attend_multistream(past_tok, past_skip, x_f, state, ctx)
            info["attn"] = A; info["n_stream"] = self.K
            return out, info
        if self.fusion == "CMA":
            toks = [x + self.mod_emb[m] for m, x in enumerate(xs)]
            tmask = torch.ones(L, L, dtype=torch.bool, device=xp.device).triu(1)   # query t hanya ke key t' <= t
            q = self.q_m
            others = [j for j in range(self.K) if j != q]
            kv = torch.cat([toks[j] for j in others], 1)                         # K = V = lima modalitas lain  [B, 5L, d]
            a, A = self.xattn(toks[q], kv, kv, tmask.repeat(1, len(others)))     # Q = Teks                     [B, L, d]
            z = self.xgate(a, xs[q])                                             # residual ke representasi teks
            Ar = A.view(B, L, len(others), L)
            ms = torch.zeros(B, self.K, device=xp.device); ms[:, others] = Ar.sum(-1).mean(1)
            info["cm_mass"] = ms.unsqueeze(1)                                    # [B, 1 (query Teks), K (sumber)]
            if self.collect and self.s_m >= 0 and self.s_m != q:
                js = others.index(self.s_m)
                lag = torch.stack([torch.diagonal(Ar[:, :, js], offset=-k, dim1=1, dim2=2).mean(-1) for k in range(L)], -1)
                info["lag_sent"] = [lag]
            x_p = self.fuse(z, c_s)
        else:                                                                # WF: bobot modalitas berbasis attention
            st = torch.stack(xs, 2) + self.mod_emb                           # [B, L, K, d]
            qsrc = xs[self.mod_names.index("Rezim")] if "Rezim" in self.mod_names else st.mean(2)
            q = self.wq(qsrc, c_s).reshape(B * L, 1, d)
            kv = st.reshape(B * L, self.K, d)
            a, A = self.wattn(q, kv, kv, torch.zeros(1, self.K, dtype=torch.bool, device=xp.device))
            alpha = A.reshape(B, L, self.K)
            x_p = self.wgate(a.reshape(B, L, d), (alpha.unsqueeze(-1) * torch.stack(xs, 2)).sum(2))
            info["alpha"] = alpha
        enc_out, state = core.encode(x_p, ctx)
        out, A = core.attend(enc_out, x_p, x_f, state, ctx)
        info["attn"] = A
        return out, info

    def attend_multistream(self, past_tok, past_skip, x_f, state, ctx):
        c = self.core
        dec_out, _ = run_rnn(c.dec, x_f, state)
        P, H = past_tok.shape[1], x_f.shape[1]
        temporal = c.gate_rnn(torch.cat([past_tok, c.rnn_proj(dec_out)], 1), torch.cat([past_skip, x_f], 1))
        enriched = c.enrich(temporal, ctx[1])
        mask = torch.ones(H, P + H, dtype=torch.bool, device=x_f.device).triu(P + 1)
        att, A = c.attn(enriched[:, P:], enriched, enriched, mask)
        x = c.gate_attn(att, enriched[:, P:])
        x = c.gate_out(c.pos_ff(x), temporal[:, P:])
        return c.head(x), A

def build_model(cfg, var_mod, mods, fusion, n_series=1, cols=None):
    return MultimodalTFT(var_mod, mods, fusion, cfg["hidden"], cfg["heads"], cfg["dropout"],
                         cfg.get("rnn", "LSTM"), cfg.get("bi", False), cfg.get("layers", 1), n_series, cols).to(DEVICE)

_cols_all = sum(MODALITIES.values(), [])
_vm = np.concatenate([[i] * len(c) for i, c in enumerate(MODALITIES.values())])
n_par = {f: sum(p.numel() for p in build_model(CFG["tft"], _vm, list(MODALITIES), f, cols=_cols_all).parameters())
         for f in ["EF", "IF", "LF", "CMA", "WF"]}
print("Jumlah parameter per strategi fusion (konfigurasi", MODE, "):", n_par)

_log('6.1 Pelatihan per split: quantile loss, AdamW, early stopping, ekstraksi interpretabilitas')
# %% [markdown]
# ### 6.1 Pelatihan per split: quantile loss, AdamW, early stopping, ekstraksi interpretabilitas
# Satu fungsi `fit_tft` dipakai untuk semua eksperimen. Dukungan multi-deret (`targets` lebih dari satu) dipakai oleh model global
# emiten (static covariate = ID emiten, sesuai Tabel 3.6).

# %%
MICRO = 64 if DEVICE == "cpu" else 32

def make_batch(X, KN, Ys, Ms, origins, sids, L, split_end):
    ix = origins[:, None] + np.arange(-L + 1, 1)[None, :]
    iy = origins[:, None] + np.arange(1, H_MAX + 1)[None, :]
    iyc = np.minimum(iy, Ys.shape[0] - 1)
    mask = (iy <= split_end) & Ms[iyc, sids[:, None]]
    t = lambda a: torch.as_tensor(a, device=DEVICE)
    return (X[t(ix)], KN[t(ix)], KN[t(iy)], t(Ys[iyc, sids[:, None]]).float(), t(mask).float(), t(sids))

def q_loss_sum(pred, y, m):
    q = Q_T.to(pred.device); e = y.unsqueeze(-1) - pred
    return (torch.maximum(q * e, (q - 1) * e).sum(-1) * m).sum()

def fit_tft(cfg, key, mods, fusion, targets=("IHSG",), seed=SEED, max_epochs=None, patience=None,
            stride=None, pred_origins=None, interp=False, perm=False, return_model=False, verbose=False, scaler=MAIN_SCALER):
    max_epochs = max_epochs or CFG["max_epochs"]; patience = patience or CFG["patience"]
    stride = stride or CFG["train_stride"]
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    L = cfg["L"]; sp = SPLITS[key]
    Xn, cols, var_mod = fold_matrix(key, mods, scaler=scaler)
    X = torch.tensor(Xn, device=DEVICE); KN = torch.tensor(KN_ALL, dtype=torch.long, device=DEVICE)
    S = len(targets)
    cs = np.array([target_scale(key, t, scaler) for t in targets])  # [S, 2]
    Ys = np.stack([(TARGETS[t] - cs[i, 0]) / cs[i, 1] for i, t in enumerate(targets)], 1)
    Ys = np.vstack([Ys, np.zeros((H_MAX, S))]).astype(np.float32)
    Ms = np.stack([td & LISTED[t] for t in targets], 1); Ms = np.vstack([Ms, np.zeros((H_MAX, S), bool)])
    i_tr, i_es0, i_es1 = (dates.get_loc(pd.Timestamp(sp[k])) for k in ["train_end", "es_start", "es_end"])
    tr_o = np.arange(L - 1, i_tr); es_o = np.arange(max(L - 1, i_es0 - 1), i_es1)
    grid = lambda o: (np.repeat(o, S), np.tile(np.arange(S), len(o)))
    model = build_model(cfg, var_mod, mods, fusion, n_series=S, cols=cols)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda"))
    is_lf = model.fusion == "LF"; KB = model.K if is_lf else 1

    def es_losses():
        tot, cnt = np.zeros(KB), 0.0
        o_all, s_all = grid(es_o)
        with torch.no_grad(), torch.autocast(**amp):
            for b in np.array_split(np.arange(len(o_all)), max(1, int(np.ceil(len(o_all) / MICRO)))):
                xp, kp, kf, yb, mb, sb = make_batch(X, KN, Ys, Ms, o_all[b], s_all[b], L, i_es1)
                out, info = model(xp, kp, kf, sb)
                if is_lf:
                    tot += np.array([q_loss_sum(info["branch"][:, m].float(), yb, mb).item() for m in range(KB)])
                else:
                    tot += q_loss_sum(out.float(), yb, mb).item()
                cnt += mb.sum().item()
        return tot / max(cnt, 1)

    best = np.full(KB, np.inf); best_state = [None] * KB; wait = np.zeros(KB, int); active = np.ones(KB, bool)
    t0 = time.time(); ep = 0
    for ep in range(max_epochs):
        model.train()
        o_ep = tr_o[rng.integers(stride)::stride]
        o_all, s_all = grid(o_ep)
        perm_i = rng.permutation(len(o_all))
        for b in np.array_split(perm_i, max(1, len(perm_i) // cfg["batch"])):
            parts = np.array_split(b, max(1, int(np.ceil(len(b) / MICRO))))
            opt.zero_grad(set_to_none=True)
            n_valid = 0.0; batches = []
            for p in parts:
                bt = make_batch(X, KN, Ys, Ms, o_all[p], s_all[p], L, i_tr); batches.append(bt); n_valid += bt[4].sum().item()
            for xp, kp, kf, yb, mb, sb in batches:
                with torch.autocast(**amp):
                    out, info = model(xp, kp, kf, sb)
                if is_lf:
                    loss = sum(q_loss_sum(info["branch"][:, m].float(), yb, mb) for m in range(KB) if active[m])
                else:
                    loss = q_loss_sum(out.float(), yb, mb)
                (loss / max(n_valid, 1)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]); opt.step()
        model.eval()
        l_es = es_losses()
        for m in range(KB):
            if not active[m]:
                continue
            if l_es[m] < best[m] - 1e-6:
                best[m], wait[m] = l_es[m], 0
                sd = model.branches[m].state_dict() if is_lf else model.state_dict()
                best_state[m] = {k: v.detach().clone() for k, v in sd.items()}
            else:
                wait[m] += 1
                active[m] = wait[m] < patience
        if verbose:
            print(f"   epoch {ep + 1:2d} ES loss {np.round(l_es, 4)}  ({time.time() - t0:.0f} dtk)")
        if not active.any():
            break
    if is_lf:
        for m in range(KB):
            model.branches[m].load_state_dict(best_state[m])
    else:
        model.load_state_dict(best_state[0])
    model.eval()

    def predict(o_all, s_all, Xuse=None, collect=False):
        Xu = X if Xuse is None else Xuse
        model.collect = collect
        P, coll = [], {}
        add = lambda k, v: coll.setdefault(k, []).append(v.float().cpu().numpy())
        with torch.no_grad(), torch.autocast(**amp):
            for b in np.array_split(np.arange(len(o_all)), max(1, int(np.ceil(len(o_all) / MICRO)))):
                xp, kp, kf, _, _, sb = make_batch(Xu, KN, Ys, Ms, o_all[b], s_all[b], L, len(Ys) - 1)
                out, info = model(xp, kp, kf, sb)
                P.append(out.float().cpu().numpy())
                if not collect:
                    continue
                A = info.get("attn")
                if A is not None:
                    A = A.float(); nS = info.get("n_stream", 1)
                    Ap = A[:, :, :nS * L].reshape(A.shape[0], A.shape[1], nS, L)          # [B,H,stream,L]
                    Ab = torch.stack([Ap[:, :h + 1].mean(1) for h in H_IDX], 1)          # [B,6,stream,L]
                    add("att_lag", Ab.sum(2))                                             # profil lag per horizon
                    if nS > 1:
                        add("att_mod_h", Ab.sum(-1))                                      # massa attention per modalitas (IF)
                    Abl = Ab.sum(2)
                    if info.get("w_past") is not None:
                        w = info["w_past"].float()
                        add("vsn", w.mean(1))
                        add("vsn_h", torch.einsum("bjl,blv->bjv", Abl, w) / Abl.sum(-1, keepdim=True))
                    if "alpha" in info:
                        al = info["alpha"].float()
                        add("alpha", al.mean(1))
                        add("alpha_h", torch.einsum("bjl,blk->bjk", Abl, al) / Abl.sum(-1, keepdim=True))
                if info.get("w_mod_vars"):
                    add("vsn", torch.cat([w.float().mean(1) for w in info["w_mod_vars"]], -1))
                for k in [k for k in info if k.startswith("beta_")]:
                    add(k, info[k].mean(1))
                if "cm_mass" in info:
                    add("cm_mass", info["cm_mass"])
                if "lag_sent" in info:
                    add("lag_sent", torch.stack(info["lag_sent"], 1))
                if "branch" in info:
                    add("branch", info["branch"][..., 1])
        P = np.concatenate(P)
        return P, {k: np.concatenate(v) for k, v in coll.items()}

    if is_lf:                                                                  # bobot Bates-Granger dari set ES
        o_all, s_all = grid(es_o)
        _, cl = predict(o_all, s_all, collect=True)
        Bq = cl["branch"]                                                       # [N, K, H]
        iy = o_all[:, None] + np.arange(1, H_MAX + 1)[None, :]
        mk = (iy <= i_es1) & Ms[np.minimum(iy, len(Ys) - 1), s_all[:, None]]
        yt = Ys[np.minimum(iy, len(Ys) - 1), s_all[:, None]]
        mse = np.array([np.mean(((Bq[:, m] - yt) ** 2)[mk]) for m in range(KB)])
        w = (1 / mse) / (1 / mse).sum()
        model.lf_w.copy_(torch.tensor(w, dtype=torch.float32, device=DEVICE))

    if pred_origins is None:
        pred_origins, _, _ = pred_windows(key, targets[0])
    res = {"es_loss": float(np.mean(best)), "epochs": ep + 1, "seconds": time.time() - t0, "cols": cols, "var_mod": var_mod}
    if is_lf:
        res["lf_w"] = model.lf_w.cpu().numpy()
    for i, t in enumerate(targets):
        s_all = np.full(len(pred_origins), i)
        Q, cl = predict(pred_origins, s_all, collect=interp)
        Q = np.sort(Q, -1) * cs[i, 1] + cs[i, 0]
        r = {"P": Q[..., 1], "Q10": Q[..., 0], "Q90": Q[..., 2], "origins": pred_origins}
        if interp:
            r.update({k: v.astype(np.float32) for k, v in cl.items() if k != "branch"})
            if "branch" in cl:
                r["branch"] = (cl["branch"] * cs[i, 1] + cs[i, 0]).astype(np.float32)
        if perm:                                                                # permutation importance per modalitas
            for m, name in enumerate(mods):
                Xp = X.clone(); j = torch.as_tensor(np.where(var_mod == m)[0], device=DEVICE)
                sh = 520 + rng.integers(0, 260)                                    # geser sirkular >= 2 tahun
                Xp[:, j] = torch.roll(X[:, j], shifts=int(sh), dims=0)
                Qp, _ = predict(pred_origins, s_all, Xuse=Xp)
                r[f"P_perm_{name}"] = (np.sort(Qp, -1)[..., 1] * cs[i, 1] + cs[i, 0]).astype(np.float32)
        res[t] = r
    if return_model:
        res["model"] = model
    return res

def run_tft(name, cfg, mods, fusion, keys=None, interp_keys=("holdout",), perm_keys=(), tgt="IHSG", **kw):
    """Latih/prediksi untuk semua split; lewati split yang hasilnya sudah tersimpan."""
    keys = keys or ALL_KEYS; log = []
    for key in keys:
        if has_pred(name, key, tgt):
            continue
        t0 = time.time()
        r = None
        for b_ in dict.fromkeys([cfg["batch"], max(16, cfg["batch"] // 2), max(16, cfg["batch"] // 4)]):
            try:                                        # GPU penuh -> kosongkan cache, ulangi dengan batch lebih kecil
                r = fit_tft(dict(cfg, batch=b_), key, mods, fusion, targets=(tgt,), interp=key in interp_keys or key in perm_keys,
                            perm=key in perm_keys, **kw)
                break
            except torch.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache()
                print(f"  {name} split {key}: OOM pada batch {b_} -> diulang dengan batch lebih kecil", flush=True)
        if r is None:
            raise RuntimeError(f"{name} split {key}: tetap OOM pada batch terkecil")
        out = dict(r[tgt]); out["meta"] = np.array([r["epochs"], r["es_loss"], r["seconds"]])
        if "lf_w" in r:
            out["lf_w"] = r["lf_w"]
        save_pred(name, key, out, tgt)
        log.append({"model": name, "split": key, "epochs": r["epochs"], "es_loss": r["es_loss"], "detik": round(time.time() - t0)})
        print(f"  {name:28s} split {str(key):8s}: {r['epochs']:2d} epoch, ES {r['es_loss']:.4f}, {time.time() - t0:5.0f} dtk", flush=True)
        del r, out; gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    if log:
        pd.DataFrame(log).to_csv(RES / "train_log.csv", mode="a", header=not (RES / "train_log.csv").exists(), index=False)

_log('6.2 Baseline RNN (LSTM, BiLSTM, GRU, BiGRU) — direct multi-output, fitur identik dengan TFT skenario penuh')
# %% [markdown]
# ### 6.2 Baseline RNN (LSTM, BiLSTM, GRU, BiGRU) — direct multi-output, fitur identik dengan TFT skenario penuh

# %%
RNN_CFG = {"LSTM": ("LSTM", False, 64), "BiLSTM": ("LSTM", True, 32), "GRU": ("GRU", False, 64), "BiGRU": ("GRU", True, 32)}
class RNNBaseline(nn.Module):
    def __init__(self, n_in, cell, bi, hidden, layers=2, dropout=0.2):
        super().__init__()
        rnn = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn = rnn(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout, bidirectional=bi)
        self.head = nn.Linear(hidden * (2 if bi else 1), H_MAX)
    def forward(self, x):
        out, _ = self.rnn(x); return self.head(out[:, -1])

def fit_rnn(name, L, key, mods=tuple(SCENARIOS["S4_Full+Rezim"]), seed=SEED, scaler=MAIN_SCALER):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sp = SPLITS[key]; Xn, cols, _ = fold_matrix(key, list(mods), scaler=scaler)
    X = torch.tensor(Xn, device=DEVICE); c, s = target_scale(key, "IHSG", scaler)
    Ys = np.r_[(y_all - c) / s, np.zeros(H_MAX)].astype(np.float32); Ms = np.r_[td, np.zeros(H_MAX, bool)]
    i_tr, i_es0, i_es1 = (dates.get_loc(pd.Timestamp(sp[k])) for k in ["train_end", "es_start", "es_end"])
    tr_o = np.arange(L - 1, i_tr); es_o = np.arange(max(L - 1, i_es0 - 1), i_es1)
    def batch(o, split_end):
        ix = o[:, None] + np.arange(-L + 1, 1)[None, :]; iy = o[:, None] + np.arange(1, H_MAX + 1)[None, :]
        iyc = np.minimum(iy, len(Ys) - 1)
        t = lambda a: torch.as_tensor(a, device=DEVICE)
        return X[t(ix)], t(Ys[iyc]), t(((iy <= split_end) & Ms[iyc]).astype(np.float32))
    cell, bi, hid = RNN_CFG[name]
    model = RNNBaseline(len(cols), cell, bi, hid).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    mse = lambda p, t, m: ((p - t) ** 2 * m).sum() / m.sum().clamp(min=1)
    xe, ye, me = batch(es_o, i_es1); best, state, wait = np.inf, None, 0
    for ep in range(CFG["rnn_epochs"]):
        model.train()
        for b in np.array_split(rng.permutation(tr_o), max(1, len(tr_o) // 64)):
            xb, yb, mb = batch(b, i_tr); loss = mse(model(xb), yb, mb)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            l = mse(model(xe), ye, me).item()
        if l < best - 1e-6:
            best, wait, state = l, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= CFG["rnn_patience"]:
                break
    model.load_state_dict(state); model.eval()
    o, _, _ = pred_windows(key)
    with torch.no_grad():
        P = np.concatenate([model(X[torch.as_tensor(b[:, None] + np.arange(-L + 1, 1)[None, :], device=DEVICE)]).cpu().numpy()
                            for b in np.array_split(o, max(1, len(o) // 256))])
    return P * s + c, ep + 1, best

_log('6.3 Uji kapasitas VRAM & waktu (konfigurasi terkecil vs terbesar Tabel 3.9) pada fold terakhir')
# %% [markdown]
# ### 6.3 Uji kapasitas VRAM & waktu (konfigurasi terkecil vs terbesar Tabel 3.9) pada fold terakhir
# Dipertahankan dari versi sebelumnya, kini untuk Early Fusion dan Late Fusion (strategi paling berat).
# Hasil disimpan ke `tables/T00a_uji_vram.csv`; bila file sudah ada, sel ini hanya menampilkannya (hapus file untuk mengulang).

# %%
f_last = FOLDS_USED[-1]
o_last, Y_last, M_last = make_windows(SPLITS[f_last]["pred_start"], SPLITS[f_last]["pred_end"])
if MODE == "SMOKE":
    TESTS = {"kecil": dict(rnn="LSTM", bi=False, layers=1, hidden=8, heads=2, dropout=0.2, lr=1e-3, batch=128, L=30, clip=0.1),
             "terbesar": dict(rnn="LSTM", bi=False, layers=2, hidden=16, heads=4, dropout=0.2, lr=1e-3, batch=128, L=40, clip=0.1)}
else:
    TESTS = {"kecil (hidden 16, 1 layer, L 30, batch 32)": dict(rnn="LSTM", bi=False, layers=1, hidden=16, heads=1, dropout=0.2, lr=1e-3, batch=32, L=30, clip=0.1),
             "terbesar (hidden 128, 3 layer, L 90, batch 128)": dict(rnn="LSTM", bi=False, layers=3, hidden=128, heads=4, dropout=0.2, lr=1e-3, batch=128, L=90, clip=0.1)}
VRAM_FP = TAB / "T00a_uji_vram.csv"
vram_rows = [] if not VRAM_FP.exists() else None          # sudah pernah dijalankan -> muat dari file
for fu in (["EF", "LF"] if vram_rows is not None else []):
    for label, cfg in TESTS.items():
        if DEVICE == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        try:
            r = fit_tft(cfg, f_last, MAIN_MODS, fu, pred_origins=o_last, max_epochs=min(CFG["max_epochs"], 3), patience=3)
            m = evaluate(r["IHSG"]["P"], Y_last, M_last)
            vram_rows.append({"fusion": fu, "konfigurasi": label, "detik": round(time.time() - t0), "epoch": r["epochs"],
                              "VRAM puncak (GB)": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else np.nan,
                              "RMSE": m["RMSE"].mean(), "TheilU2": m["TheilU2"].mean()})
        except torch.OutOfMemoryError:
            vram_rows.append({"fusion": fu, "konfigurasi": label, "detik": round(time.time() - t0), "epoch": np.nan,
                              "VRAM puncak (GB)": "OOM", "RMSE": np.nan, "TheilU2": np.nan})
if vram_rows is not None:
    pd.DataFrame(vram_rows).to_csv(VRAM_FP, index=False)
display(pd.read_csv(VRAM_FP).round(5))

_log('6.4 Uji cepat 4 varian encoder-decoder pada fold terakhir (konfigurasi dasar, Early Fusion)')
# %% [markdown]
# ### 6.4 Uji cepat 4 varian encoder-decoder pada fold terakhir (konfigurasi dasar, Early Fusion)
# Hasil disimpan ke `tables/T00b_*.csv`; bila sudah ada, sel ini hanya menampilkannya.

# %%
base_cfg = dict(CFG["tft"])
QV_FP, QVH_FP = TAB / "T00b_uji_cepat_varian.csv", TAB / "T00c_uji_cepat_varian_diracc.csv"
rows, per_h = [], []
for name, (rnn, bi) in ({} if QV_FP.exists() else {"TFT-LSTM": ("LSTM", False), "TFT-BiLSTM": ("LSTM", True),
                                                    "TFT-GRU": ("GRU", False), "TFT-BiGRU": ("GRU", True)}).items():
    if DEVICE == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    r = fit_tft({**base_cfg, "rnn": rnn, "bi": bi}, f_last, MAIN_MODS, "EF", pred_origins=o_last)
    m = evaluate(r["IHSG"]["P"], Y_last, M_last)
    rows.append({"varian": name, "detik": round(time.time() - t0), "epoch": r["epochs"],
                 "VRAM_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1) if DEVICE == "cuda" else np.nan,
                 "RMSE_rata2": m["RMSE"].mean(), "TheilU2_rata2": m["TheilU2"].mean(), "DirAcc_rata2": m["DirAcc"].mean()})
    per_h.append(m.set_index("H")["DirAcc"].rename(name))
if rows:
    pd.DataFrame(rows).to_csv(QV_FP, index=False); pd.concat(per_h, axis=1).to_csv(QVH_FP)
display(pd.read_csv(QV_FP).round(5))
print("Directional Accuracy (%) per horizon:"); display(pd.read_csv(QVH_FP, index_col=0).round(2))


_log('7. Optimasi Hyperparameter: Optuna (TPE) vs Bayesian Optimization (GP-EI)')
# %% [markdown]
# ## 7. Optimasi Hyperparameter: Optuna (TPE) vs Bayesian Optimization (GP-EI)
# Fungsi objektif (BAB III 3.5): rata-rata RMSE validasi seluruh fold × seluruh horizon (target validasi dipotong di `val_end`).
# * `FULL`: 4 varian encoder-decoder × 2 metode × 50 trial × 10 fold, ruang pencarian Tabel 3.9.
# * `QUICK`: hanya TFT-LSTM (EF, skenario penuh), 6 trial per metode, 2 fold, epoch ≤ 6, hidden {16, 32} (keterbatasan CPU).
#   Hasil QUICK hanya demonstrasi alur — dengan 6 trial TPE praktis masih fase *random startup*. `SMOKE`: 2 trial, 1 fold.
#
# Konfigurasi terbaik TFT-LSTM (Early Fusion) dipakai untuk **semua** strategi fusion & skenario fitur supaya perbandingan adil
# (yang berubah hanya cara fusion/kombinasi fitur). Opsional `TUNE_FUSIONS = True`: tiap fusion juga di-tuning sendiri (Optuna,
# `TUNE_FUSION_TRIALS` trial) dan dilaporkan sebagai uji robustness di Bagian 8.3.

# %%
import optuna
from skopt import gp_minimize
from skopt.space import Real, Integer
optuna.logging.set_verbosity(optuna.logging.WARNING)
TUNE_DIR = RES / "tuning"; TUNE_DIR.mkdir(exist_ok=True)
LOG_FILE = TUNE_DIR / "tuning_log.csv"
N_TRIALS = CFG["tune_trials"]
SPACE = {
    "TFT-LSTM":   dict(rnn="LSTM", bi=False, hidden=[16, 32, 64, 128], dropout=(0.2, 0.4), lr=(1e-4, 1e-2), batch=[32, 64, 128], layers=[1, 2, 3]),
    "TFT-BiLSTM": dict(rnn="LSTM", bi=True,  hidden=[8, 16, 32, 64],   dropout=(0.2, 0.4), lr=(1e-4, 1e-2), batch=[32, 64],      layers=[1, 2]),
    "TFT-GRU":    dict(rnn="GRU",  bi=False, hidden=[16, 32, 64, 128], dropout=(0.1, 0.3), lr=(1e-4, 5e-3), batch=[32, 64, 128], layers=[1, 2, 3]),
    "TFT-BiGRU":  dict(rnn="GRU",  bi=True,  hidden=[8, 16, 32, 64],   dropout=(0.1, 0.3), lr=(1e-4, 5e-3), batch=[32, 64],      layers=[1, 2]),
}
COMMON = dict(heads=[1, 2, 4], L=[30, 60, 90], clip=(0.01, 1.0))
if CFG["tune_variants"] != "all":
    SPACE = {v: SPACE[v] for v in CFG["tune_variants"]}
if MODE == "QUICK":                                   # batas CPU
    SPACE = {v: dict(sp, hidden=[16, 32], layers=[1, 2]) for v, sp in SPACE.items()}
if MODE == "SMOKE":
    SPACE = {v: dict(sp, hidden=[8, 12], layers=[1, 2], batch=[64, 128]) for v, sp in SPACE.items()}
    COMMON = dict(COMMON, L=[30, 40])
TUNE_FOLDS = CFG["tune_folds"]
TUNE_WIN = {k: make_windows(SPLITS[k]["pred_start"], SPLITS[k]["pred_end"]) for k in TUNE_FOLDS}
TUNE_MODS = MAIN_MODS

def cv_rmse(cfg, fusion="EF", folds=None):
    mets, t0 = [], time.time()
    try:
        for k in (folds or TUNE_FOLDS):
            o, Y, Mk = TUNE_WIN[k]
            r = fit_tft(cfg, k, TUNE_MODS, fusion, pred_origins=o, max_epochs=CFG["tune_epochs"],
                        patience=CFG["patience"] if MODE == "FULL" else 2)
            mets.append(evaluate(r["IHSG"]["P"], Y, Mk)[["RMSE", "TheilU2", "DirAcc"]].mean())
        mets = pd.DataFrame(mets)
        return float(mets["RMSE"].mean()), list(mets["RMSE"].round(7)), time.time() - t0, \
               {"TheilU2": float(mets["TheilU2"].mean()), "DirAcc": float(mets["DirAcc"].mean())}
    except torch.OutOfMemoryError:                     # GPU penuh: kosongkan cache, trial dicatat gagal lalu di-prune
        torch.cuda.empty_cache()
        return 1.0, None, time.time() - t0, {"TheilU2": np.nan, "DirAcc": np.nan}
    finally:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

def log_trial(variant, method, n, cfg, rmse, fold_rmse, sec, extra, x=None, fusion="EF"):
    row = {"variant": variant, "fusion": fusion, "method": method, "trial": n, "rmse_val": rmse, "theilU2_val": extra["TheilU2"],
           "diracc_val": extra["DirAcc"], "seconds": round(sec),
           "params": json.dumps({k: cfg[k] for k in ["hidden", "dropout", "lr", "batch", "layers", "heads", "L", "clip"]}),
           "fold_rmse": json.dumps(fold_rmse), "x": json.dumps(x)}
    pd.DataFrame([row]).to_csv(LOG_FILE, mode="a", header=not LOG_FILE.exists(), index=False)
    print(f"[{variant}-{fusion} | {method}] trial {n + 1:2d}: RMSE {rmse:.6f}  Theil U2 {extra['TheilU2']:.4f}  "
          f"DirAcc {extra['DirAcc']:.2f}%  ({sec / 60:.1f} mnt)", flush=True)

def read_log():
    if not LOG_FILE.exists():
        return pd.DataFrame(columns=["variant", "fusion", "method", "trial", "rmse_val", "x", "params"])
    d = pd.read_csv(LOG_FILE)
    if "fusion" not in d:
        d["fusion"] = "EF"
    return d

def run_optuna(variant, fusion="EF", n_trials=None, folds=None, tag=""):
    sp = SPACE[variant]; n_trials = n_trials or N_TRIALS
    sname = (f"{variant}_{MODE}" if fusion == "EF" else f"{variant}_{fusion}_{MODE}") + tag
    study = optuna.create_study(study_name=sname, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                storage=f"sqlite:///{TUNE_DIR / 'optuna.db'}", load_if_exists=True)
    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    def objective(trial):
        cfg = dict(rnn=sp["rnn"], bi=sp["bi"],
                   hidden=trial.suggest_categorical("hidden", sp["hidden"]),
                   dropout=trial.suggest_float("dropout", *sp["dropout"]),
                   lr=trial.suggest_float("lr", *sp["lr"], log=True),
                   batch=trial.suggest_categorical("batch", sp["batch"]),
                   layers=trial.suggest_categorical("layers", sp["layers"]),
                   heads=trial.suggest_categorical("heads", COMMON["heads"]),
                   L=trial.suggest_categorical("L", COMMON["L"]),
                   clip=trial.suggest_float("clip", *COMMON["clip"], log=True))
        rmse, fr, sec, extra = cv_rmse(cfg, fusion, folds)
        log_trial(variant, "Optuna", trial.number, cfg, rmse, fr, sec, extra, fusion=fusion)
        if rmse >= 1.0:
            raise optuna.TrialPruned()
        return rmse
    if n_trials - done > 0:
        study.optimize(objective, n_trials=n_trials - done)

def run_bo(variant, fusion="EF", n_trials=None):
    sp = SPACE[variant]
    dims = [Integer(0, len(sp["hidden"]) - 1, name="hidden"), Real(*sp["dropout"], name="dropout"),
            Real(*sp["lr"], prior="log-uniform", name="lr"), Integer(0, len(sp["batch"]) - 1, name="batch"),
            Integer(0, len(sp["layers"]) - 1, name="layers"), Integer(0, len(COMMON["heads"]) - 1, name="heads"),
            Integer(0, len(COMMON["L"]) - 1, name="L"), Real(*COMMON["clip"], prior="log-uniform", name="clip")]
    to_cfg = lambda x: dict(rnn=sp["rnn"], bi=sp["bi"], hidden=sp["hidden"][int(x[0])], dropout=float(x[1]), lr=float(x[2]),
                            batch=sp["batch"][int(x[3])], layers=sp["layers"][int(x[4])], heads=COMMON["heads"][int(x[5])],
                            L=COMMON["L"][int(x[6])], clip=float(x[7]))
    prev = read_log(); prev = prev[(prev["variant"] == variant) & (prev["method"] == "BO") & (prev["fusion"] == fusion)]
    NT = n_trials or N_TRIALS
    x0 = [json.loads(v) for v in prev["x"]] or None; y0 = list(prev["rmse_val"]) or None
    n_done = 0 if y0 is None else len(y0)
    if NT - n_done <= 0:
        return
    counter = {"n": n_done}
    def objective(x):
        x = [int(v) if isinstance(v, (np.integer, int)) else float(v) for v in x]
        cfg = to_cfg(x); rmse, fr, sec, extra = cv_rmse(cfg, fusion)
        log_trial(variant, "BO", counter["n"], cfg, rmse, fr, sec, extra, x=x, fusion=fusion); counter["n"] += 1
        return rmse
    gp_minimize(objective, dims, acq_func="EI", n_calls=NT - n_done,
                n_initial_points=max(0, min(10, NT // 2) - n_done), x0=x0, y0=y0, random_state=SEED)

for variant in SPACE:
    run_optuna(variant)
    run_bo(variant)
def fu_trials(variant, fu):
    """Trial Optuna (berhasil) untuk (varian, fusion) + jumlah fold yang dievaluasi tiap trial."""
    d = read_log(); d = d[(d["variant"] == variant) & (d["fusion"] == fu) & (d["method"] == "Optuna") & (d["rmse_val"] < 1.0)].copy()
    d["nf"] = d["fold_rmse"].map(lambda s: len(json.loads(s)) if isinstance(s, str) and s.startswith("[") else 0)
    return d
def fu_protocol_full(variant, fu):
    d = fu_trials(variant, fu)
    return len(TUNE_FOLDS) > len(FU_FOLDS) and (d["nf"] == len(TUNE_FOLDS)).sum() >= FU_TRIALS
FU_TAG = "_f" + "-".join(map(str, FU_FOLDS))
if TUNE_FUSIONS:                     # tuning per fusion untuk keempat varian (protokol FU_TRIALS trial, fold FU_FOLDS)
    for variant in [v_ for v_ in SPACE if v_ in VSHORT]:
        for fu in ["IF", "LF", "CMA", "WF"]:
            if fu_protocol_full(variant, fu):
                print(f"[{variant}-{fu}] sudah ada >= {FU_TRIALS} trial 10-fold -> dipilih ulang dari log (fold {FU_FOLDS})")
                continue
            run_optuna(variant, fu, n_trials=FU_TRIALS, folds=FU_FOLDS, tag=FU_TAG)

# %%
log = read_log(); log = log[log["rmse_val"] < 1.0].copy()
best_tab = log.loc[log.groupby(["variant", "fusion", "method"])["rmse_val"].idxmin()][
    ["variant", "fusion", "method", "rmse_val", "theilU2_val", "diracc_val", "params", "seconds"]]
savetab(best_tab, "T12_tuning_terbaik", index=False); display(best_tab)
log["best_so_far"] = log.sort_values("trial").groupby(["variant", "fusion", "method"])["rmse_val"].cummin()
fig, axes = plt.subplots(1, len(SPACE), figsize=(5 * len(SPACE), 3.8), squeeze=False)
for ax, v in zip(axes[0], SPACE):
    for meth, sty in [("Optuna", "-o"), ("BO", "--s")]:
        s = log[(log["variant"] == v) & (log["method"] == meth) & (log["fusion"] == "EF")].sort_values("trial")
        ax.plot(s["trial"] + 1, s["best_so_far"], sty, label=meth, ms=4)
    ax.set_title(v); ax.set_xlabel("Trial"); ax.set_ylabel("RMSE validasi terbaik"); ax.legend()
fig.suptitle("Kurva konvergensi Optuna (TPE) vs Bayesian Optimization (GP-EI)", y=1.03)
fig.tight_layout(); save(fig, "M0_konvergensi_tuning", FIGR); plt.show()

def best_cfg(variant="TFT-LSTM", fusion="EF"):
    b = log[(log["variant"] == variant) & (log["fusion"] == fusion)]
    if not len(b):
        return dict(CFG["tft"], rnn=SPACE.get(variant, SPACE["TFT-LSTM"])["rnn"], bi=SPACE.get(variant, {"bi": False})["bi"])
    p = json.loads(b.loc[b["rmse_val"].idxmin(), "params"])
    return dict(p, rnn="GRU" if "GRU" in variant else "LSTM", bi="Bi" in variant)
def best_fu_cfg(variant, fu):
    """Konfigurasi terbaik (varian, fusion) dengan aturan seragam: FU_TRIALS trial Optuna pertama, skor = rata-rata RMSE fold FU_FOLDS."""
    d = fu_trials(variant, fu); nT, nF = len(TUNE_FOLDS), len(FU_FOLDS)
    if fu_protocol_full(variant, fu):
        c = d[d["nf"] == nT].sort_values("trial").head(FU_TRIALS).copy()
        c["score"] = c["fold_rmse"].map(lambda s: float(np.mean(json.loads(s)[-nF:])))
        src = f"{len(c)} trial 10-fold, dipilih ulang pada fold {FU_FOLDS}"
    else:
        c = d[d["nf"] == nF].sort_values("trial").head(FU_TRIALS).copy(); c["score"] = c["rmse_val"]
        src = f"{len(c)} trial pada fold {FU_FOLDS}"
    if not len(c):
        return None, "belum di-tuning"
    b = c.loc[c["score"].idxmin()]; sp = SPACE[variant]
    return dict(json.loads(b["params"]), rnn=sp["rnn"], bi=sp["bi"]), f"{src}; RMSE fold {FU_FOLDS} = {b['score']:.6f}"
BEST = best_cfg("TFT-LSTM")
print("Konfigurasi terbaik TFT-LSTM (dipakai semua strategi fusion):", BEST)
json.dump(BEST, open(RES / "best_cfg.json", "w"), indent=1)


_log('8. Eksperimen Utama')
# %% [markdown]
# ## 8. Eksperimen Utama
# ### 8.1 Baseline RNN (Tabel 3.11) — lookback dipilih dari OOS validasi

# %%
FUSIONS = ["EF", "IF", "LF", "CMA", "WF"]
FUSION_NAME = {"EF": "Early", "IF": "Intermediate", "LF": "Late", "CMA": "Cross-Modal Attn", "WF": "Weighted"}
t0 = time.time()
for name in RNN_CFG:
    for L in CFG["rnn_lookbacks"]:
        for key in ALL_KEYS:
            mname = f"{name}_L{L}"
            if has_pred(mname, key):
                continue
            P, n_ep, es = fit_rnn(name, L, key, mods=tuple(MAIN_MODS))
            save_pred(mname, key, {"P": P, "Q10": P, "Q90": P, "origins": pred_windows(key)[0], "meta": np.array([n_ep, es, 0])})
            print(f"  {mname:12s} split {str(key):8s}: {n_ep} epoch ({time.time() - t0:.0f} dtk)", flush=True)

def mean_rmse(model, split="val"):
    z = get_eval_set(model, split)
    return evaluate(z["P"], z["Y"], z["M"])["RMSE"].mean()
lb = pd.DataFrame({name: {L: mean_rmse(f"{name}_L{L}") for L in CFG["rnn_lookbacks"]} for name in RNN_CFG})
BEST_L = lb.idxmin().to_dict()
for name, L in BEST_L.items():                                   # salin lookback terpilih sebagai nama model final
    for key in ALL_KEYS:
        if not has_pred(name, key):
            save_pred(name, key, load_pred(f"{name}_L{L}", key))
print("RMSE OOS-validasi rata-rata horizon per lookback:"); display(lb)
print("Lookback terpilih:", BEST_L)

_log('8.2 Studi ablasi fitur (Tabel 3.12) — TFT-LSTM Early Fusion')
# %% [markdown]
# ### 8.2 Studi ablasi fitur (Tabel 3.12) — TFT-LSTM Early Fusion
# Skenario pelengkap `S3a` (+Sentimen saja) dan `S3b` (+Teknikal saja) memisahkan kontribusi sentimen dan teknikal yang pada
# Tabel 3.12 digabung; bila korpus *full_text* tersedia, `S3c` (+Teks saja) dan `S5` (+Teks) mengukur nilai tambah teks penuh.

# %%
BEST = json.load(open(RES / "best_cfg.json")) if (RES / "best_cfg.json").exists() else dict(CFG["tft"], rnn="LSTM", bi=False)
ABL_NAME = {scn: ("TFT-EF" if scn == MAIN_SCN else f"TFT-EF_{scn}") for scn in SCENARIOS}
VAL_INTERP = tuple(ALL_KEYS)
for scn, mods in SCENARIOS.items():
    print(f"Skenario {scn}: {mods}")
    run_tft(ABL_NAME[scn], BEST, mods, "EF", interp_keys=VAL_INTERP if scn == MAIN_SCN else ("holdout",),
            perm_keys=("holdout",) if scn == MAIN_SCN else ())

_log('8.3 Perbandingan 5 strategi fusion (TFT-LSTM, skenario fitur terlengkap)')
# %% [markdown]
# ### 8.3 Perbandingan 5 strategi fusion (TFT-LSTM, skenario fitur terlengkap)

# %%
for fu in [f for f in FUSIONS[1:] if f != "CMA"]:     # CMA kini memakai Q = Teks -> hanya dilatih sebagai TFT-{varian}-CMA (8.4b)
    print(f"Fusion {fu} ({FUSION_NAME[fu]})")
    run_tft(f"TFT-{fu}", BEST, MAIN_MODS, fu, interp_keys=VAL_INTERP, perm_keys=("holdout",))

_log('8.4 Grid strategi fusion × varian encoder-decoder (LSTM, BiLSTM, GRU, BiGRU — Tabel 3.10)')
# %% [markdown]
# ### 8.4 Grid strategi fusion × varian encoder-decoder (LSTM, BiLSTM, GRU, BiGRU — Tabel 3.10)
# `FULL`: seluruh fold; `QUICK`/`SMOKE`: fold validasi terakhir + holdout. Pada mode FULL tiap varian memakai hasil tuning-nya
# sendiri; pada mode lain varian bidirectional memakai hidden ½ agar jumlah parameter setara (Tabel 3.9).

# %%
VARIANTS = {"TFT-LSTM": ("LSTM", False), "TFT-BiLSTM": ("LSTM", True), "TFT-GRU": ("GRU", False), "TFT-BiGRU": ("GRU", True)}
VARIANT_KEYS = [k for k in CFG["variant_folds"] if k in FOLDS_USED] + ["holdout"]
def variant_cfg(var):
    tuned = log[log["variant"] == var] if "log" in globals() and len(log) else []
    if len(tuned):
        return best_cfg(var)
    rnn, bi = VARIANTS[var]
    c = dict(BEST, rnn=rnn, bi=bi)
    if bi:
        c["hidden"] = max(8, BEST["hidden"] // 2); c["layers"] = min(BEST.get("layers", 1), 2)
    return c
def grid_name(var, fu):
    return f"TFT-{VSHORT.get(var, var[4:])}-{fu}"

_log('8.4b Model utama: 4 varian × 5 fusion = 20 model TFT')
# %% [markdown]
# ### 8.4b Model utama: 4 varian × 5 fusion = 20 model TFT
# Setiap varian memakai hyperparameter hasil tuning-nya sendiri (Optuna + BO, 50 trial, 10 fold) untuk kelima strategi fusion;
# tidak ada tuning tambahan per fusion. Dilatih pada seluruh fold + holdout, interpretabilitas disimpan untuk semua split,
# permutation importance pada holdout. Nama: TFT-{varian}-{fusion}. TFT-LSTM-{fusion} identik dengan TFT-{fusion} (disalin).

# %%
CFG20, CFG20_SRC = {}, {}
for var, v in VSHORT.items():
    for fu in FUSIONS:
        nm = f"TFT-{v}-{fu}"
        CFG20[nm], CFG20_SRC[nm] = best_cfg(var), f"hasil tuning {var} (Optuna + BO, 50 trial, 10 fold)"
TFT20 = list(CFG20)
_REC = RES / "cfg20.json"; _rec = json.load(open(_REC)) if _REC.exists() else {}
def ensure_cfg(name, cfg):
    """Prediksi tersimpan hanya dipakai bila dibuat dengan konfigurasi yang sama; bila berubah, dihapus lalu dilatih ulang.
    Model CMA juga dicatat dengan modalitas query-nya, sehingga CMA versi lama (semua modalitas sebagai query) dilatih ulang."""
    if "-CMA" in name:
        cfg = dict(cfg, cma_query=CMA_QUERY)
    if _rec.get(name) != cfg:
        for f_ in PRED_DIR.glob(f"{name}__*.npz"):
            f_.unlink()
        _rec[name] = cfg; json.dump(_rec, open(_REC, "w"), indent=1)
savetab(pd.DataFrame([{"model": m, "konfigurasi": json.dumps(CFG20[m]), "sumber": CFG20_SRC[m]} for m in TFT20]),
        "T12b_konfigurasi_20_model", index=False)
for nm in TFT20:
    ensure_cfg(nm, CFG20[nm])
    src_m = f"TFT-{nm.split('-')[-1]}"                            # TFT-LSTM-* identik dengan model utama lama TFT-* -> salin
    if nm.startswith("TFT-LSTM-") and CFG20[nm] == BEST and not nm.endswith("-CMA"):
        for key in ALL_KEYS:
            if not has_pred(nm, key) and has_pred(src_m, key):
                save_pred(nm, key, load_pred(src_m, key))
    run_tft(nm, CFG20[nm], MAIN_MODS, nm.split("-")[-1], interp_keys=VAL_INTERP, perm_keys=("holdout",))

# Ablasi S1–S5 untuk tiap varian (konfigurasi EF varian tersebut); S5 = model utama TFT-{varian}-EF
ABLV = {}
for var, v in VSHORT.items():
    for scn, mods in SCENARIOS.items():
        if v == "LSTM":
            ABLV[(var, scn)] = ABL_NAME[scn] if scn != MAIN_SCN else "TFT-LSTM-EF"
        elif scn == MAIN_SCN:
            ABLV[(var, scn)] = f"TFT-{v}-EF"
        else:
            nm = f"TFT-{v}-EF_{scn}"; ensure_cfg(nm, CFG20[f"TFT-{v}-EF"])
            run_tft(nm, CFG20[f"TFT-{v}-EF"], mods, "EF", interp_keys=("holdout",)); ABLV[(var, scn)] = nm

_log('8.5 Ringkasan metrik seluruh model (OOS validasi gabungan & holdout)')
# %% [markdown]
# ### 8.5 Ringkasan metrik seluruh model (OOS validasi gabungan & holdout)

# %%
BENCH = ["RW", "HM", "ARIMA"] + list(RNN_CFG)
MAIN_MODELS = BENCH + TFT20
def metrics_table(models, split, tgt="IHSG"):
    rows = []
    for m in models:
        if split == "holdout" and not has_pred(m, "holdout", tgt):
            continue
        if split == "val" and not all(has_pred(m, k, tgt) for k in FOLDS_USED):
            continue
        z = get_eval_set(m, split, tgt)
        hm = hm_forecast(z["origins"], tgt)
        ev = evaluate(z["P"], z["Y"], z["M"], P_bench=hm); ev.insert(0, "model", m); rows.append(ev)
    return pd.concat(rows, ignore_index=True)

MET = {sp: metrics_table(MAIN_MODELS, sp) for sp in ["val", "holdout"]}
for sp in MET:
    savetab(MET[sp].round(6), f"T13_metrik_model_{sp}", index=False)
COLS_SHOW = ["RMSE", "TheilU2", "R2_OS_HM", "DirAcc", "TheilU_cum", "DirAcc_cum", "IC_cum"]
for sp, title in [("val", "OOS validasi gabungan"), ("holdout", "Holdout 2025–2026")]:
    print(f"\n=== {title}: Theil U2 (lintasan harian; < 1 = lebih baik dari random walk) ===")
    display(MET[sp].pivot(index="model", columns="H", values="TheilU2").reindex(MAIN_MODELS).round(4))
    print(f"=== {title}: DirAcc kumulatif t+1..t+H (%) ===")
    display(MET[sp].pivot(index="model", columns="H", values="DirAcc_cum").reindex(MAIN_MODELS).round(2))

def per_fold_metrics(models, tgt="IHSG"):
    """Seperti versi lama: metrik per fold (target validasi dipotong di val_end), lalu dirata-ratakan antar fold."""
    rows = []
    for m in models:
        for k in FOLDS_USED:
            if not has_pred(m, k, tgt):
                continue
            z = load_pred(m, k, tgt); o, Y, Mk = make_windows(SPLITS[k]["pred_start"], SPLITS[k]["pred_end"], tgt=tgt)
            ev = evaluate(z["P"], Y, Mk); ev.insert(0, "fold", k); ev.insert(0, "model", m); rows.append(ev)
    d = pd.concat(rows, ignore_index=True)
    return d, d.groupby(["model", "H"])[["RMSE", "MAE", "R2", "TheilU2", "DirAcc"]].mean().reset_index()
fold_detail, fold_mean = per_fold_metrics(MAIN_MODELS)
savetab(fold_detail.round(6), "T13b_metrik_per_fold", index=False); savetab(fold_mean.round(6), "T13c_metrik_rata2_fold", index=False)
print("\n=== Rata-rata metrik per fold validasi (format versi lama): RMSE ===")
display(fold_mean.pivot(index="model", columns="H", values="RMSE").reindex(MAIN_MODELS).round(6))

score = MET["val"][MET["val"]["model"].isin(TFT20)].groupby("model")["RMSE"].mean()   # 20 model, RMSE validasi rata-rata horizon
BEST_MODEL = score.idxmin(); BEST_FUSION = BEST_MODEL.split("-")[-1]; BEST_CFG = CFG20[BEST_MODEL]
BEST_VAR = "TFT-" + BEST_MODEL.split("-")[1]
print(f"\nModel TFT terbaik dari 20 model (RMSE OOS-validasi rata-rata horizon): {BEST_MODEL}")
savetab(score.sort_values().rename("RMSE val rata-rata").reset_index(), "T13e_peringkat_20_model_val", index=False)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
for ax, col, ttl in zip(axes, ["TheilU2", "TheilU_cum", "DirAcc_cum"], ["Theil U2 lintasan", "Theil U kumulatif", "DirAcc kumulatif (%)"]):
    piv = MET["holdout"].pivot(index="H", columns="model", values=col)
    for m in MAIN_MODELS:
        if m in piv:
            ax.plot(range(len(piv)), piv[m], marker="o", ms=3, lw=2.2 if m.startswith("TFT") else 1,
                    ls="-" if m.startswith("TFT") else "--", label=m)
    ax.set_xticks(range(len(piv))); ax.set_xticklabels([f"H+{h}" for h in piv.index])
    ax.axhline(1 if "Theil" in col else 50, color="k", lw=0.7); ax.set_title(f"Holdout: {ttl}")
axes[-1].legend(fontsize=7, ncol=2)
fig.tight_layout(); save(fig, "M1_metrik_holdout_per_horizon", FIGR); plt.show()

_log('8.6 Perbandingan skema *feature scaling*: RobustScaler vs StandardScaler (Tabel 3.5)')
# %% [markdown]
# ### 8.6 Perbandingan skema *feature scaling*: RobustScaler vs StandardScaler (Tabel 3.5)
# Model, hyperparameter, fold, dan seed identik; hanya scaler (fitur & target) yang berbeda. Dijalankan untuk kelima strategi fusion
# (TFT-LSTM) dan keempat baseline RNN. Uji signifikansi ada di Bagian 9.3.

# %%
SCALER_MODELS = {m: ("tft", m.split("-")[-1]) for m in TFT20} | {name: ("rnn", name) for name in RNN_CFG}
OTHER = [s_ for s_ in SCALERS if s_ != MAIN_SCALER]
def scaler_name(m, sc):
    return m if sc == MAIN_SCALER else f"{m}_{ {'standard': 'std', 'robust': 'rob'}[sc] }"
for sc in OTHER:
    for m, (kind, arg) in SCALER_MODELS.items():
        nm = scaler_name(m, sc)
        if kind == "tft":
            ensure_cfg(nm, CFG20[m])
            if m.startswith("TFT-LSTM-") and CFG20[m] == BEST and not m.endswith("-CMA"):
                old_std = scaler_name(f"TFT-{m.split('-')[-1]}", sc)
                for key in ALL_KEYS:
                    if not has_pred(nm, key) and has_pred(old_std, key):
                        save_pred(nm, key, load_pred(old_std, key))
            run_tft(nm, CFG20[m], MAIN_MODS, arg, interp_keys=(), scaler=sc)
        else:
            for key in ALL_KEYS:
                if has_pred(nm, key):
                    continue
                P, n_ep, es = fit_rnn(arg, BEST_L[arg], key, mods=tuple(MAIN_MODS), scaler=sc)
                save_pred(nm, key, {"P": P, "Q10": P, "Q90": P, "origins": pred_windows(key)[0], "meta": np.array([n_ep, es, 0])})
                print(f"  {nm:14s} split {str(key):8s}: {n_ep} epoch", flush=True)
sc_rows = []
for split in ["val", "holdout"]:
    for m in SCALER_MODELS:
        for sc in SCALERS:
            nm = scaler_name(m, sc)
            if split == "holdout" and not has_pred(nm, "holdout"):
                continue
            z = get_eval_set(nm, split); ev = evaluate(z["P"], z["Y"], z["M"])
            ev.insert(0, "scaler", sc); ev.insert(0, "model", m); ev.insert(0, "split", split); sc_rows.append(ev)
scaler_met = pd.concat(sc_rows, ignore_index=True)
savetab(scaler_met.round(6), "T13d_metrik_robust_vs_standard", index=False)
for split in ["val", "holdout"]:
    p = scaler_met[scaler_met["split"] == split].pivot_table(index="model", columns=["H", "scaler"], values="RMSE")
    print(f"\n[{split}] RMSE lintasan: RobustScaler vs StandardScaler"); display(p.round(6))
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
for ax, split in zip(axes, ["val", "holdout"]):
    p = scaler_met[scaler_met["split"] == split].pivot_table(index="model", columns="scaler", values="RMSE", aggfunc="mean")
    ((p[OTHER[0]] / p[MAIN_SCALER] - 1) * 100).reindex(list(SCALER_MODELS)).plot(kind="bar", ax=ax, color="tab:purple")
    ax.axhline(0, color="k", lw=0.7); ax.set_ylabel(f"RMSE {OTHER[0]} / {MAIN_SCALER} − 1 (%)")
    ax.set_title(f"{split}: positif = {MAIN_SCALER.capitalize()}Scaler lebih baik"); ax.tick_params(axis="x", rotation=30)
fig.tight_layout(); save(fig, "M5_robust_vs_standard", FIGR); plt.show()

# %%
if os.environ.get("SKRIPSI_STOP_AFTER_TRAIN") == "1":      # proses pembantu (GPU kedua): hanya melatih model, tanpa analysis
    print("SKRIPSI_STOP_AFTER_TRAIN=1 -> training selesai, analisis dilewati (dijalankan oleh proses utama).")
    raise SystemExit(0)


_log('9. Uji Statistik Kinerja Peramalan')
# %% [markdown]
# ## 9. Uji Statistik Kinerja Peramalan
# | Uji | Pertanyaan | Catatan |
# |---|---|---|
# | **Diebold-Mariano + koreksi HLN** | Apakah loss dua model berbeda signifikan? | varians HAC (Bartlett, lag H−1) karena jendela tumpang tindih |
# | **Clark-West** | Apakah model mengalahkan *random walk*? | uji yang tepat untuk model *nested* (RW ⊂ model); DM bias ke RW |
# | **Pesaran-Timmermann** | Apakah ketepatan arah lebih baik dari kebetulan? | memperhitungkan proporsi naik/turun |
# | **Model Confidence Set** (Hansen dkk., 2011) | Model mana yang termasuk himpunan model terbaik? | bootstrap stasioner |
# | **SPA test** (Hansen, 2005) | Adakah model yang mengalahkan RW setelah koreksi *data snooping*? | |
# | **Giacomini-White kondisional** | Apakah keunggulan relatif bergantung pada rezim? | instrumen = dummy rezim horizon-spesifik |
# | **Mincer-Zarnowitz** | Apakah ramalan tak bias & efisien (a=0, b=1)? Apakah informatif (b>0)? | |
# | **Forecast encompassing (HLN 1998)** | Apakah model A sudah memuat seluruh informasi model B? | |
# | **Ljung-Box / ARCH-LM / JB pada galat** | Apakah galat H+1 *white noise*? | |
# | **Kupiec & Christoffersen** | Apakah interval P10–P90 TFT terkalibrasi (cakupan 80%)? | |
#
# Uji dilakukan pada dua jenis loss: **lintasan** (rata-rata galat kuadrat harian t+1..t+H) dan **kumulatif** (galat kuadrat return
# kumulatif t+1..t+H). Karena origin berdekatan saling tumpang tindih, ukuran sampel efektif horizon panjang kira-kira n/H —
# p-value H+130 dan H+260 (terutama di holdout) harus dibaca hati-hati.

# %%
from statsmodels.stats.multitest import multipletests
from arch.bootstrap import MCS, SPA
ALPHA = 0.05

def window_stats(z, H):
    ok = ~np.isnan(z["Y"][:, H - 1]); mk = z["M"][ok, :H]
    P, Y = z["P"][ok, :H], z["Y"][ok, :H]
    with np.errstate(invalid="ignore"):
        path = np.where(mk, (P - Y) ** 2, np.nan); path = np.nanmean(path, 1)
        cwp = np.nanmean(np.where(mk, 2 * Y * P, np.nan), 1)
    C, Ch = np.where(mk, Y, 0).sum(1), np.where(mk, P, 0).sum(1)
    keep = mk.any(1)
    return {"path": path[keep], "cum": ((Ch - C) ** 2)[keep], "C": C[keep], "Ch": Ch[keep], "cw_path": cwp[keep],
            "origins": z["origins"][ok][keep], "y1": Y[keep, 0], "p1": P[keep, 0], "m1": mk[keep, 0],
            "q10": z.get("Q10", z["P"])[ok][keep, 0], "q90": z.get("Q90", z["P"])[ok][keep, 0]}

def hac_var_mean(d, lag):
    d = d - d.mean(); n = len(d); v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return max(v, 1e-30) / n

def dm_test(l1, l2, h):
    d = np.asarray(l1) - np.asarray(l2); d = d[~np.isnan(d)]; n = len(d)
    if n < 10:
        return np.nan, np.nan
    lag = int(min(max(h - 1, 0), n // 4))
    stat = d.mean() / np.sqrt(hac_var_mean(d, lag))
    hln = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-3))
    stat *= hln
    return stat, 2 * stats.t.sf(abs(stat), n - 1)

def cw_test(f, h):
    f = np.asarray(f); f = f[~np.isnan(f)]; n = len(f)
    if n < 10:
        return np.nan, np.nan
    t = f.mean() / np.sqrt(hac_var_mean(f, int(min(max(h - 1, 0), n // 4))))
    return t, stats.norm.sf(t)

def pt_test(pred, act):
    x, y = (np.asarray(pred) > 0).astype(float), (np.asarray(act) > 0).astype(float); n = len(x)
    P = np.mean(x == y); px, py = x.mean(), y.mean()
    Ps = py * px + (1 - py) * (1 - px)
    vP = Ps * (1 - Ps) / n
    vS = ((2 * py - 1) ** 2 * px * (1 - px) + (2 * px - 1) ** 2 * py * (1 - py)) / n + 4 * py * px * (1 - py) * (1 - px) / n ** 2
    if vP - vS <= 0:
        return np.nan, np.nan
    s = (P - Ps) / np.sqrt(vP - vS)
    return s, stats.norm.sf(s)

def ols_hac(y, X, lag):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(max(lag, 1))})

def mz_test(C, Ch, h):
    if np.std(Ch) == 0:
        return np.nan, np.nan, np.nan, np.nan
    r = ols_hac(C, sm.add_constant(Ch), min(h - 1, len(C) // 4))
    w = r.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True)
    return r.params[0], r.params[1], float(w.pvalue), r.pvalues[1]

def encompass(C, Ch1, Ch2, h):
    e1, e2 = C - Ch1, C - Ch2
    if np.allclose(e1, e2):
        return np.nan, np.nan
    r = ols_hac(e1, (e1 - e2)[:, None], min(h - 1, len(C) // 4))
    return r.params[0], stats.norm.sf(r.tvalues[0])         # H0: model 1 meng-encompass model 2

def kupiec(hit, p=0.8):
    n, x = len(hit), hit.sum()
    if x in (0, n):
        return np.nan
    ph = x / n
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - ph) - x * np.log(ph))
    return stats.chi2.sf(lr, 1)

def christoffersen(hit):
    h = hit.astype(int); a, b = h[:-1], h[1:]
    n00, n01, n10, n11 = [((a == i) & (b == j)).sum() for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]]
    p01, p11 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(a), 1)
    ll = lambda q, k0, k1: (k0 * np.log(1 - q) if k0 else 0) + (k1 * np.log(q) if k1 else 0)
    if p in (0, 1):
        return np.nan
    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return stats.chi2.sf(lr, 1)

EVAL = {}
def eval_set(model, split, tgt="IHSG"):
    k = (model, split, tgt)
    if k not in EVAL:
        EVAL[k] = get_eval_set(model, split, tgt)
    return EVAL[k]
def available(models, split, tgt="IHSG"):
    keys = FOLDS_USED if split == "val" else ["holdout"]
    return [m for m in models if all(has_pred(m, k, tgt) for k in keys)]

_log('9.1 Setiap model vs Random Walk: Diebold-Mariano, Clark-West, Pesaran-Timmermann')
# %% [markdown]
# ### 9.1 Setiap model vs Random Walk: Diebold-Mariano, Clark-West, Pesaran-Timmermann

# %%
rw_rows = []
for split in ["val", "holdout"]:
    rw = eval_set("RW", split)
    for m in available(MAIN_MODELS, split):
        if m == "RW":
            continue
        z = eval_set(m, split)
        for H in HORIZONS:
            a, b = window_stats(z, H), window_stats(rw, H)
            dmp, pdmp = dm_test(a["path"], b["path"], H)
            dmc, pdmc = dm_test(a["cum"], b["cum"], H)
            cwp, pcwp = cw_test(a["cw_path"], H)
            cwc, pcwc = cw_test(a["C"] ** 2 - ((a["C"] - a["Ch"]) ** 2 - a["Ch"] ** 2), H)
            pt, ppt = pt_test(a["Ch"], a["C"])
            rw_rows.append({"split": split, "model": m, "H": H, "n": len(a["path"]),
                            "MSE rasio lintasan": a["path"].mean() / b["path"].mean(),
                            "DM lintasan": dmp, "p DM lintasan": pdmp, "DM kumulatif": dmc, "p DM kumulatif": pdmc,
                            "CW lintasan": cwp, "p CW lintasan": pcwp, "CW kumulatif": cwc, "p CW kumulatif": pcwc,
                            "DirAcc kum (%)": np.mean(np.sign(a["Ch"]) == np.sign(a["C"])) * 100, "PT": pt, "p PT": ppt})
vs_rw = pd.DataFrame(rw_rows)
savetab(vs_rw.round(5), "T14_uji_vs_random_walk", index=False)
def stars(p):
    return "" if pd.isna(p) else "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""
for split in ["val", "holdout"]:
    v = vs_rw[vs_rw["split"] == split].copy()
    v["sel"] = v["MSE rasio lintasan"].round(4).astype(str) + v["p CW lintasan"].map(stars)
    print(f"\n[{split}] rasio MSE lintasan terhadap RW (bintang = Clark-West signifikan: * 10%, ** 5%, *** 1%)")
    display(v.pivot(index="model", columns="H", values="sel"))
    v["sel2"] = v["DirAcc kum (%)"].round(1).astype(str) + v["p PT"].map(stars)
    print(f"[{split}] DirAcc kumulatif (%) (bintang = Pesaran-Timmermann signifikan)")
    display(v.pivot(index="model", columns="H", values="sel2"))

_log('9.2 Antar model: matriks Diebold-Mariano (koreksi Holm), Model Confidence Set, dan SPA')
# %% [markdown]
# ### 9.2 Antar model: matriks Diebold-Mariano (koreksi Holm), Model Confidence Set, dan SPA

# %%
def pairwise_dm(models, split, H, kind="path"):
    W = {m: window_stats(eval_set(m, split), H)[kind] for m in models}
    S = pd.DataFrame(index=models, columns=models, dtype=float); Pm = S.copy()
    for a_, b_ in itertools.permutations(models, 2):
        S.loc[a_, b_], Pm.loc[a_, b_] = dm_test(W[a_], W[b_], H)
    iu = [(a_, b_) for a_, b_ in itertools.combinations(models, 2)]
    adj = multipletests([Pm.loc[a_, b_] for a_, b_ in iu], method="holm")[1] if iu else []
    Padj = Pm.copy()
    for (a_, b_), pv in zip(iu, adj):
        Padj.loc[a_, b_] = Padj.loc[b_, a_] = pv
    return S, Padj

def mcs_spa(models, split, H, kind="path", reps=1000):
    W = pd.DataFrame({m: window_stats(eval_set(m, split), H)[kind] for m in models}).dropna()
    bs = int(max(5, min(H, len(W) // 10)))
    mcs = MCS(W, size=0.10, reps=reps, block_size=bs, method="R", bootstrap="stationary", seed=SEED); mcs.compute()
    spa = SPA(W["RW"], W.drop(columns="RW"), reps=reps, block_size=bs, bootstrap="stationary", seed=SEED); spa.compute()
    return mcs.pvalues["Pvalue"].reindex(models), spa.pvalues

mcs_rows, spa_rows = [], []
for split in ["val", "holdout"]:
    models = available(MAIN_MODELS, split)
    for H in HORIZONS:
        for kind in ["path", "cum"]:
            pv, sp = mcs_spa(models, split, H, kind, reps=200 if MODE == "SMOKE" else 1000)
            for m in models:
                mcs_rows.append({"split": split, "H": H, "loss": kind, "model": m, "MCS p": pv[m], "dalam MCS 90%": pv[m] >= 0.10})
            spa_rows.append({"split": split, "H": H, "loss": kind, **{f"SPA p ({k})": v for k, v in sp.items()}})
mcs_tab = pd.DataFrame(mcs_rows); spa_tab = pd.DataFrame(spa_rows)
savetab(mcs_tab.round(4), "T16_model_confidence_set", index=False); savetab(spa_tab.round(4), "T17_spa_vs_rw", index=False)
for split in ["val", "holdout"]:
    print(f"\n[{split}] p-value MCS (loss lintasan; ≥ 0.10 = termasuk himpunan model terbaik 90%)")
    display(mcs_tab[(mcs_tab["split"] == split) & (mcs_tab["loss"] == "path")].pivot(index="model", columns="H", values="MCS p").round(3))
print("SPA (H0: tidak ada model yang lebih baik dari RW):"); display(spa_tab.round(3))

S, Padj = pairwise_dm(available(MAIN_MODELS, "holdout"), "holdout", 22, "cum")
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(S.astype(float), annot=S.round(2).astype(str) + Padj.map(stars), fmt="", cmap="RdBu", center=0, ax=ax,
            cbar_kws={"label": "statistik DM (negatif = model baris lebih baik)"})
ax.set_title("DM-HLN antar model, holdout, loss kumulatif H+22 (bintang: p Holm)")
fig.tight_layout(); save(fig, "M2_dm_pairwise_holdout_H22", FIGR); plt.show()
dm_all = []
for split in ["val", "holdout"]:
    for H in HORIZONS:
        S, Padj = pairwise_dm(available(MAIN_MODELS, split), split, H, "path")
        dm_all.append(S.stack().rename("DM").to_frame().join(Padj.stack().rename("p_holm")).assign(split=split, H=H))
savetab(pd.concat(dm_all).round(4), "T15_dm_pairwise_semua")

_log('9.3 Signifikansi antar kombinasi fitur (ablasi) dan antar strategi fusion')
# %% [markdown]
# ### 9.3 Signifikansi antar kombinasi fitur (ablasi) dan antar strategi fusion
# Ablasi bersifat *nested* (skenario besar memuat skenario kecil) → dilaporkan DM dan Clark-West versi umum
# (f = e²_kecil − (e²_besar − (ŷ_kecil − ŷ_besar)²)).

# %%
def cw_nested(z_small, z_big, H):
    a, b = window_stats(z_small, H), window_stats(z_big, H)
    f = (a["C"] - a["Ch"]) ** 2 - ((b["C"] - b["Ch"]) ** 2 - (a["Ch"] - b["Ch"]) ** 2)
    return cw_test(f, H)

ABL_PAIRS = [("S1_Baseline", "S2_Fundamental"), ("S2_Fundamental", "S3a_Fund+Sent"), ("S2_Fundamental", "S3b_Fund+Tek"),
             ("S2_Fundamental", "S3_Multimodal"), ("S3_Multimodal", "S4_Full+Rezim")]
if TEXT_AVAILABLE:
    ABL_PAIRS += [("S2_Fundamental", "S3c_Fund+Teks"), ("S4_Full+Rezim", "S5_Full+Teks")]
abl_rows = []
for var in VSHORT:
  abl_models = {scn: ABLV[(var, scn)] for scn in SCENARIOS}
  for split in ["val", "holdout"]:
    for small, big in ABL_PAIRS:
        ms, mb = abl_models[small], abl_models[big]
        if not (available([ms, mb], split) == [ms, mb]):
            continue
        zs, zb = eval_set(ms, split), eval_set(mb, split)
        for H in HORIZONS:
            a, b = window_stats(zs, H), window_stats(zb, H)
            dmp, pdmp = dm_test(b["path"], a["path"], H); dmc, pdmc = dm_test(b["cum"], a["cum"], H)
            cw, pcw = cw_nested(zs, zb, H)
            abl_rows.append({"varian": var, "split": split, "dari": small, "ke": big, "H": H,
                             "ΔRMSE lintasan (%)": (np.sqrt(b["path"].mean()) / np.sqrt(a["path"].mean()) - 1) * 100,
                             "ΔRMSE kumulatif (%)": (np.sqrt(b["cum"].mean()) / np.sqrt(a["cum"].mean()) - 1) * 100,
                             "DM lintasan": dmp, "p DM lintasan": pdmp, "DM kumulatif": dmc, "p DM kumulatif": pdmc,
                             "CW kumulatif": cw, "p CW": pcw})
abl_tab = pd.DataFrame(abl_rows)
savetab(abl_tab.round(4), "T18_signifikansi_ablasi", index=False)
_abl_inv = {m: (var, scn) for (var, scn), m in ABLV.items()}
for sp in ["val", "holdout"]:
    t = metrics_table(list(ABLV.values()), sp)
    t.insert(1, "varian", t["model"].map(lambda m: _abl_inv[m][0])); t.insert(2, "skenario", t["model"].map(lambda m: _abl_inv[m][1]))
    print(f"\n[{sp}] Ablasi Early Fusion per varian: Theil U2 rata-rata horizon")
    display(t.groupby(["varian", "skenario"])["TheilU2"].mean().unstack().reindex(columns=list(SCENARIOS)).round(4))
    t.round(6).to_csv(TAB / f"T18b_metrik_ablasi_{sp}.csv", index=False)
print("Uji inkremental (ΔRMSE negatif = penambahan fitur memperbaiki; p CW < 0.05 = perbaikan signifikan):")
display(abl_tab.round(3))

fu_rows = []
for var, v in VSHORT.items():
  for split in ["val", "holdout"]:
    for fu in FUSIONS[1:]:
        m, ef = f"TFT-{v}-{fu}", f"TFT-{v}-EF"
        if available([ef, m], split) != [ef, m]:
            continue
        for H in HORIZONS:
            a, b = window_stats(eval_set(m, split), H), window_stats(eval_set(ef, split), H)
            dmp, pdmp = dm_test(a["path"], b["path"], H); dmc, pdmc = dm_test(a["cum"], b["cum"], H)
            lam, penc = encompass(a["C"], a["Ch"], b["Ch"], H)
            fu_rows.append({"varian": var, "split": split, "fusion": fu, "H": H,
                            "ΔRMSE lintasan vs EF (%)": (np.sqrt(a["path"].mean() / b["path"].mean()) - 1) * 100,
                            "p DM lintasan": pdmp, "ΔRMSE kum vs EF (%)": (np.sqrt(a["cum"].mean() / b["cum"].mean()) - 1) * 100,
                            "p DM kum": pdmc, "λ encompass (fusion ⊇ EF?)": lam, "p (H0: fusion meng-encompass EF)": penc})
fu_tab = pd.DataFrame(fu_rows)
savetab(fu_tab.round(4), "T19_signifikansi_fusion_vs_EF", index=False)
display(fu_tab.round(3))

_log('9.3b Signifikansi RobustScaler vs StandardScaler (DM-HLN; statistik negatif = skema utama lebih baik)')
# %% [markdown]
# ### 9.3b Signifikansi RobustScaler vs StandardScaler (DM-HLN; statistik negatif = skema utama lebih baik)

# %%
scl_rows = []
for split in ["val", "holdout"]:
    for m in SCALER_MODELS:
        for sc in OTHER:
            a_m, b_m = m, scaler_name(m, sc)
            if available([a_m, b_m], split) != [a_m, b_m]:
                continue
            for H in HORIZONS:
                a, b = window_stats(eval_set(a_m, split), H), window_stats(eval_set(b_m, split), H)
                dmp, pdmp = dm_test(a["path"], b["path"], H); dmc, pdmc = dm_test(a["cum"], b["cum"], H)
                scl_rows.append({"split": split, "model": m, "pembanding": sc, "H": H,
                                 f"RMSE {MAIN_SCALER}": np.sqrt(a["path"].mean()), f"RMSE {sc}": np.sqrt(b["path"].mean()),
                                 "DM lintasan": dmp, "p DM lintasan": pdmp, "DM kumulatif": dmc, "p DM kumulatif": pdmc})
scl_tab = pd.DataFrame(scl_rows)
savetab(scl_tab.round(5), "T19b_signifikansi_scaler", index=False)
if len(scl_tab):
    t = scl_tab.copy(); t["cell"] = t["DM lintasan"].round(2).astype(str) + t["p DM lintasan"].map(stars)
    for split in ["val", "holdout"]:
        print(f"[{split}] DM {MAIN_SCALER} vs {OTHER[0]} (negatif = {MAIN_SCALER} lebih baik; bintang = signifikan)")
        display(t[t["split"] == split].pivot(index="model", columns="H", values="cell"))

_log('9.4 Grid fusion × varian encoder-decoder')
# %% [markdown]
# ### 9.4 Grid fusion × varian encoder-decoder

# %%
grid_rows = []
for var, v in VSHORT.items():
    for fu in FUSIONS:
        m, mc = f"TFT-{v}-{fu}", None
        for split in ["val", "holdout"]:
            if available([m], split) != [m]:
                continue
            z = eval_set(m, split); ev = evaluate(z["P"], z["Y"], z["M"])
            zc = None
            evc = evaluate(zc["P"], zc["Y"], zc["M"]) if zc is not None else None
            for H in HORIZONS:
                r = ev[ev["H"] == H].iloc[0]
                ws = window_stats(z, H)
                row = {"split": split, "varian": var, "fusion": fu, "H": H, "RMSE": r["RMSE"], "MAE": r["MAE"],
                       "MAPE harga (%)": float(np.nanmean(np.abs(np.exp(ws["Ch"] - ws["C"]) - 1)) * 100),   # harga t+H implisit
                       "TheilU2": r["TheilU2"], "DirAcc_cum": r["DirAcc_cum"]}
                if evc is not None:
                    a, b = window_stats(z, H), window_stats(zc, H)
                    row.update({"TheilU2 konfigurasi EF": evc[evc["H"] == H].iloc[0]["TheilU2"],
                                "p DM tuned vs konfigurasi EF": dm_test(a["path"], b["path"], H)[1]})
                grid_rows.append(row)
grid_tab = pd.DataFrame(grid_rows)
savetab(grid_tab.round(6), "T20_grid_fusion_varian_holdout", index=False)   # berisi split val & holdout
for sp in ["val", "holdout"]:
    print(f"[{sp}] RMSE, MAE (log-return harian) dan MAPE harga IHSG t+H (%), rata-rata horizon, per varian × fusion:")
    display(grid_tab[grid_tab["split"] == sp].groupby(["varian", "fusion"])[["RMSE", "MAE", "MAPE harga (%)", "TheilU2"]].mean()
            .round(6).reindex(pd.MultiIndex.from_product([list(VSHORT), FUSIONS])))
# Ringkasan akurasi SEMUA model dalam satu tabel: naive (RW, HM), ARIMA, baseline RNN (tanpa fusion), dan 20 model TFT
acc_rows = []
for split in ["val", "holdout"]:
    for m in available(MAIN_MODELS, split):
        z = eval_set(m, split); ev = evaluate(z["P"], z["Y"], z["M"])
        for H in HORIZONS:
            r = ev[ev["H"] == H].iloc[0]; ws = window_stats(z, H)
            q = vs_rw[(vs_rw["split"] == split) & (vs_rw["model"] == m) & (vs_rw["H"] == H)]
            acc_rows.append({"split": split, "model": m,
                             "kelompok": ("Naive" if m in ("RW", "HM") else "ARIMA" if m == "ARIMA" else
                                          "RNN (tanpa fusion)" if m in RNN_CFG else "TFT"), "H": H,
                             "RMSE": r["RMSE"], "MAE": r["MAE"],
                             "MAPE harga (%)": float(np.nanmean(np.abs(np.exp(ws["Ch"] - ws["C"]) - 1)) * 100),
                             "TheilU2": r["TheilU2"], "DirAcc_cum": r["DirAcc_cum"],
                             "p DM vs RW": q["p DM lintasan"].iloc[0] if len(q) else np.nan,
                             "p CW vs RW": q["p CW lintasan"].iloc[0] if len(q) else np.nan})
acc_tab = savetab(pd.DataFrame(acc_rows).round(6), "T13f_akurasi_semua_model", index=False)
for sp in ["val", "holdout"]:
    t = acc_tab[acc_tab["split"] == sp]
    print(f"[{sp}] Akurasi semua model (rata-rata horizon): naive, ARIMA, RNN tanpa fusion, dan 20 TFT")
    display(t.groupby(["kelompok", "model"], sort=False)[["RMSE", "MAE", "MAPE harga (%)", "TheilU2", "DirAcc_cum"]].mean().round(6))
fig, axes = plt.subplots(1, 3, figsize=(20, 4))
for ax, (sp, col, fmt, cm, ttl) in zip(axes, [("val", "TheilU2", ".4f", "RdYlGn_r", "Validasi: Theil U2"),
                                              ("holdout", "TheilU2", ".4f", "RdYlGn_r", "Holdout: Theil U2"),
                                              ("holdout", "DirAcc_cum", ".1f", "RdYlGn", "Holdout: DirAcc kumulatif (%)")]):
    g_ = grid_tab[grid_tab["split"] == sp].groupby(["varian", "fusion"])[col].mean().unstack().reindex(index=list(VSHORT), columns=FUSIONS)
    sns.heatmap(g_, annot=True, fmt=fmt, cmap=cm, ax=ax); ax.set_title(f"{ttl} rata-rata horizon (20 model)")
fig.tight_layout(); save(fig, "M3_grid_fusion_varian", FIGR); plt.show()

_log('9.5 Efisiensi & bias ramalan (Mincer-Zarnowitz), diagnostik galat, kalibrasi interval kuantil')
# %% [markdown]
# ### 9.5 Efisiensi & bias ramalan (Mincer-Zarnowitz), diagnostik galat, kalibrasi interval kuantil

# %%
diag_rows, mz_rows, cov_rows = [], [], []
for split in ["val", "holdout"]:
    for m in available(MAIN_MODELS, split):
        z = eval_set(m, split)
        for H in HORIZONS:
            w = window_stats(z, H); a, b, pj, pb = mz_test(w["C"], w["Ch"], H)
            mz_rows.append({"split": split, "model": m, "H": H, "a": a, "b": b, "p (a=0,b=1)": pj, "p (b=0)": pb})
        w = window_stats(z, 1); e = (w["y1"] - w["p1"])[w["m1"]]
        lb = acorr_ljungbox(e, lags=[10, 22], return_df=True)
        diag_rows.append({"split": split, "model": m, "bias (bp)": e.mean() * 1e4, "p bias": stats.ttest_1samp(e, 0).pvalue,
                          "LB(10) p": lb.loc[10, "lb_pvalue"], "LB(22) p": lb.loc[22, "lb_pvalue"],
                          "ARCH-LM(5) p": het_arch(e, nlags=5)[1], "JB p": stats.jarque_bera(e).pvalue,
                          "galat white noise?": "Ya" if lb.loc[10, "lb_pvalue"] > ALPHA else "Tidak"})
        if m.startswith("TFT"):
            hit = ((w["y1"] >= w["q10"]) & (w["y1"] <= w["q90"]))[w["m1"]]
            row = {"split": split, "model": m, "cakupan H+1 (%)": hit.mean() * 100, "Kupiec p": kupiec(hit), "Christoffersen p": christoffersen(hit)}
            ok = ~np.isnan(z["Y"])
            for H in HORIZONS:
                mk = z["M"][:, :H] & ok[:, :H]
                y_, lo, hi = z["Y"][:, :H][mk], z["Q10"][:, :H][mk], z["Q90"][:, :H][mk]
                row[f"cakupan ≤H+{H} (%)"] = np.mean((y_ >= lo) & (y_ <= hi)) * 100
                pin = lambda q, p_: np.mean(np.maximum(q * (y_ - p_), (q - 1) * (y_ - p_)))
                row[f"pinball ≤H+{H}"] = (pin(.1, lo) + pin(.5, z["P"][:, :H][mk]) + pin(.9, hi)) / 3
            cov_rows.append(row)
mz_tab, diag_tab, cov_tab = pd.DataFrame(mz_rows), pd.DataFrame(diag_rows), pd.DataFrame(cov_rows)
savetab(mz_tab.round(4), "T21_mincer_zarnowitz", index=False); savetab(diag_tab.round(4), "T22_diagnostik_galat", index=False)
savetab(cov_tab.round(4), "T23_kalibrasi_interval", index=False)
print("Mincer-Zarnowitz (holdout, kumulatif): b > 0 signifikan = ramalan informatif")
display(mz_tab[mz_tab["split"] == "holdout"].pivot(index="model", columns="H", values="p (b=0)").round(3))
print("Diagnostik galat H+1:"); display(diag_tab.round(3))
print("Kalibrasi interval P10–P90 (target 80%):"); display(cov_tab.round(3))


_log('10. Pemodelan per Emiten: cukup diturunkan dari IHSG, atau tiap emiten perlu dimodelkan sendiri?')
# %% [markdown]
# ## 10. Pemodelan per Emiten: cukup diturunkan dari IHSG, atau tiap emiten perlu dimodelkan sendiri?
# Empat pendekatan dibandingkan untuk 14 emiten *big-cap* (holdout; fold validasi mengikuti `variant_folds`):
#
# | Pendekatan | Cara |
# |---|---|
# | **TopDown** | r̂ᵢ = αᵢ + βᵢ·r̂_IHSG — ramalan IHSG model terbaik dipetakan dengan beta CAPM yang diestimasi pada data latih |
# | **TopDown-Rezim** | sama, tetapi βᵢ berbeda per rezim (rezim H+1 di titik asal) |
# | **Individual** | TFT (fusion terbaik) dilatih khusus dengan target return emiten tersebut |
# | **Global** | satu TFT untuk 15 deret (IHSG + 14 emiten) dengan *static covariate* ID emiten (Tabel 3.6) |
#
# Dibandingkan juga dengan RW dan HM. Uji: DM (vs RW dan antarpendekatan), Clark-West vs RW, MCS per emiten,
# Mincer-Zarnowitz (apakah ramalan top-down informatif untuk emiten).

# %%
EM_RUN = CFG["emiten"] or EMITEN
EM_KEYS = [k for k in CFG["variant_folds"] if k in FOLDS_USED] + ["holdout"]
def listed_train(key, tgt, n=120):
    return ((dates <= pd.Timestamp(SPLITS[key]["train_end"])) & td & LISTED[tgt]).sum() >= n

for e in EM_RUN:                                              # benchmark per emiten
    for key in EM_KEYS:
        o, _, _ = pred_windows(key, e)
        for name, P in [("RW", np.zeros((len(o), H_MAX))), ("HM", hm_forecast(o, e))]:
            if not has_pred(name, key, e):
                save_pred(name, key, {"P": P, "Q10": P, "Q90": P, "origins": o}, e)

EM_MARK = RES / "emiten_fusion.txt"                       # fusion yang dipakai model per emiten yang tersimpan
EM_TAG = json.dumps({"model": BEST_MODEL, "cfg": BEST_CFG}, sort_keys=True)
if EM_MARK.exists() and EM_MARK.read_text().strip() != EM_TAG:
    print(f"Model terbaik/konfigurasinya berubah (sekarang {BEST_MODEL}): model per emiten dilatih ulang")
    for f_ in PRED_DIR.glob("*.npz"):
        if f_.name.split("__")[0] in ("TopDown", "TopDown-Rezim", "Individual", "Global"):
            f_.unlink()
EM_MARK.write_text(EM_TAG)

# TopDown & TopDown-Rezim dari ramalan IHSG model terbaik
for key in EM_KEYS:
    zI = load_pred(BEST_MODEL, key)
    lab1 = REGIME[key]["labels"]["lab1"].reindex(dates).ffill().fillna("Bearish").values
    fit = (dates <= pd.Timestamp(SPLITS[key]["es_end"])) & td
    for e in EM_RUN:
        if has_pred("TopDown-Rezim", key, e):
            continue
        ok = fit & LISTED[e]
        if ok.sum() < 60:
            continue
        X_ = sm.add_constant(TARGETS["IHSG"][ok]); b = sm.OLS(TARGETS[e][ok], X_).fit().params
        save_pred("TopDown", key, {"P": b[0] + b[1] * zI["P"], "Q10": b[0] + b[1] * zI["Q10"], "Q90": b[0] + b[1] * zI["Q90"],
                                   "origins": zI["origins"], "beta": np.array(b)}, e)
        br = {}
        for r in REG:
            okr = ok & (lab1 == r)
            br[r] = sm.OLS(TARGETS[e][okr], sm.add_constant(TARGETS["IHSG"][okr])).fit().params if okr.sum() > 30 else b
        ro = lab1[zI["origins"]]
        a_ = np.array([br[r][0] for r in ro])[:, None]; b_ = np.array([br[r][1] for r in ro])[:, None]
        save_pred("TopDown-Rezim", key, {"P": a_ + b_ * zI["P"], "Q10": a_ + b_ * zI["Q10"], "Q90": a_ + b_ * zI["Q90"],
                                         "origins": zI["origins"]}, e)

# Individual: satu TFT per emiten
for e in EM_RUN:
    keys = [k for k in EM_KEYS if listed_train(k, e)]
    run_tft("Individual", BEST_CFG, MAIN_MODS, BEST_FUSION, keys=keys, interp_keys=(), tgt=e)

# Global: satu TFT multi-deret (IHSG + emiten) dengan ID emiten sebagai static covariate
GLOBAL_T = ("IHSG",) + tuple(EM_RUN)
for key in EM_KEYS:
    if all(has_pred("Global", key, t) for t in GLOBAL_T):
        continue
    t0 = time.time()
    r = fit_tft(BEST_CFG, key, MAIN_MODS, BEST_FUSION, targets=GLOBAL_T, stride=CFG["global_stride"])
    for t in GLOBAL_T:
        save_pred("Global", key, dict(r[t]), t)
    print(f"  Global split {key}: {r['epochs']} epoch, {time.time() - t0:.0f} dtk", flush=True)

# %%
APPROACH = ["RW", "HM", "TopDown", "TopDown-Rezim", "Individual", "Global"]
em_rows, em_mcs = [], []
for e in EM_RUN:
    zs = {a: eval_set(a, "holdout", e) for a in APPROACH if has_pred(a, "holdout", e)}
    for H in HORIZONS:
        W = {a: window_stats(z, H) for a, z in zs.items()}
        for a, w in W.items():
            row = {"emiten": e, "sektor": GROUP_OF[e], "H": H, "pendekatan": a,
                   "RMSE": np.sqrt(w["path"].mean()), "TheilU2": np.sqrt(w["path"].mean() / W["RW"]["path"].mean()),
                   "DirAcc_cum": np.mean(np.sign(w["Ch"]) == np.sign(w["C"])) * 100}
            if a != "RW":
                row["p DM vs RW"] = dm_test(w["path"], W["RW"]["path"], H)[1]
                row["p CW vs RW"] = cw_test(w["cw_path"], H)[1]
            if a in ("Individual", "Global") and "TopDown" in W:
                row["DM vs TopDown"], row["p DM vs TopDown"] = dm_test(w["path"], W["TopDown"]["path"], H)
            if a == "TopDown":
                _, bb, _, pb = mz_test(w["C"], w["Ch"], H); row["MZ b"], row["MZ p(b=0)"] = bb, pb
            em_rows.append(row)
        L_ = pd.DataFrame({a: w["path"] for a, w in W.items()}).dropna()
        if len(L_) > 20 and L_.shape[1] > 2:
            mcs = MCS(L_, size=0.10, reps=200 if MODE == "SMOKE" else 1000, block_size=int(max(5, min(H, len(L_) // 10))),
                      method="R", bootstrap="stationary", seed=SEED); mcs.compute()
            for a, p in mcs.pvalues["Pvalue"].items():
                em_mcs.append({"emiten": e, "H": H, "pendekatan": a, "MCS p": p})
em_tab, em_mcs = pd.DataFrame(em_rows), pd.DataFrame(em_mcs)
savetab(em_tab.round(5), "T24_emiten_pendekatan_holdout", index=False); savetab(em_mcs.round(4), "T25_emiten_mcs", index=False)

best_app = em_tab.loc[em_tab.groupby(["emiten", "H"])["RMSE"].idxmin()]
print("Pendekatan dengan RMSE terendah per emiten × horizon (holdout):")
display(best_app.pivot(index="emiten", columns="H", values="pendekatan").reindex(EM_RUN))
summ = (em_mcs.assign(in_mcs=em_mcs["MCS p"] >= 0.10).groupby(["H", "pendekatan"])["in_mcs"].mean().unstack() * 100).round(0)
print("% emiten di mana pendekatan termasuk MCS 90% (holdout, loss lintasan):"); display(summ)
td_ = em_tab[em_tab["pendekatan"] == "TopDown"].pivot(index="emiten", columns="H", values="MZ p(b=0)")
print("Mincer-Zarnowitz p(b=0) ramalan TopDown (kecil = ramalan IHSG informatif untuk emiten):"); display(td_.round(3))

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
piv = em_tab[em_tab["H"] == 22].pivot(index="emiten", columns="pendekatan", values="TheilU2").reindex(EM_RUN)[[a for a in APPROACH if a != "RW"]]
sns.heatmap(piv, annot=True, fmt=".3f", cmap="RdYlGn_r", center=1, ax=axes[0]); axes[0].set_title("Theil U2 per emiten, H+22 (holdout)")
r2 = coint_beta["R² thd IHSG"].reindex(EM_RUN)
gain = (em_tab[(em_tab["pendekatan"] == "Individual")].groupby("emiten")["RMSE"].mean() /
        em_tab[(em_tab["pendekatan"] == "TopDown")].groupby("emiten")["RMSE"].mean() - 1).reindex(EM_RUN) * 100
axes[1].scatter(r2, gain)
for e in EM_RUN:
    axes[1].annotate(e, (r2[e], gain[e]), fontsize=8)
axes[1].axhline(0, color="k", lw=0.7); axes[1].set_xlabel("R² return emiten terhadap IHSG")
axes[1].set_ylabel("RMSE Individual / TopDown − 1 (%)"); axes[1].set_title("Kapan emiten perlu model sendiri? (negatif = Individual lebih baik)")
fig.tight_layout(); save(fig, "E1_emiten_pendekatan", FIGR); plt.show()
print(f"Korelasi R² vs keunggulan model individual: {stats.spearmanr(r2, gain, nan_policy='omit')[0]:.2f}")

# Tabel pendukung BAB IV: pendekatan terbaik di antara 4 pendekatan pemodelan (tanpa RW dan HM) dan uji Global vs TopDown
t24 = em_tab[em_tab["pendekatan"].isin(["TopDown", "TopDown-Rezim", "Individual", "Global"])]
print("Pendekatan pemodelan dengan RMSE terendah per emiten × horizon (holdout; tanpa RW & HM):")
display(t24.loc[t24.groupby(["emiten", "H"])["RMSE"].idxmin()].pivot(index="emiten", columns="H", values="pendekatan").reindex(EM_RUN))
print("Global vs TopDown (DM-HLN, negatif = Global lebih baik), per emiten × horizon:")
display(em_tab[em_tab["pendekatan"] == "Global"].pivot(index="emiten", columns="H", values="p DM vs TopDown").reindex(EM_RUN).round(4))
print("Theil U2 Global per emiten × horizon:")
display(em_tab[em_tab["pendekatan"] == "Global"].pivot(index="emiten", columns="H", values="TheilU2").reindex(EM_RUN).round(4))


_log('11. Kinerja per Rezim dan per Horizon')
# %% [markdown]
# ## 11. Kinerja per Rezim dan per Horizon
# Setiap origin diberi label rezim **horizon-spesifik** (HMM horizon H dari split yang sama), lalu kinerja dihitung per rezim.
# Uji: DM vs RW di dalam rezim dan **Giacomini-White kondisional** (instrumen: dummy rezim) —
# H0: selisih loss model vs RW bernilai nol di setiap rezim (model tidak lebih baik/buruk secara sistematis di rezim mana pun).

# %%
def origin_labels(split, H, origins):
    if split == "holdout":
        return REGIME["holdout"]["labels"][f"lab{H}"].reindex(dates[origins]).ffill().fillna("Bearish").values
    starts = np.array([dates.get_loc(SPLITS[k]["pred_start"]) - 1 for k in FOLDS_USED])
    fk = np.array(FOLDS_USED)[np.searchsorted(starts, origins, side="right") - 1]
    out = np.empty(len(origins), object)
    for k in FOLDS_USED:
        m = fk == k
        out[m] = REGIME[k]["labels"][f"lab{H}"].reindex(dates[origins[m]]).ffill().fillna("Bearish").values
    return out

def gw_test(d, lab, h):
    """H0: E[d_t | rezim] = 0 untuk semua rezim (dummy rezim yang muncul, tanpa konstanta -> selalu full rank)."""
    X = pd.DataFrame({r: (lab == r).astype(float) for r in REG if (lab == r).sum() > 0})
    r = ols_hac(np.asarray(d), X.values, min(h - 1, len(d) // 4))
    with warnings.catch_warnings():                     # rezim berupa blok panjang -> kovarians HAC bisa hampir singular
        warnings.simplefilter("ignore")
        w = r.wald_test(np.eye(X.shape[1]), scalar=True)
    return float(w.statistic), float(w.pvalue)

REG_MODELS = ["HM", "ARIMA"] + list(RNN_CFG) + TFT20
rg_rows, gw_rows = [], []
for split in ["val", "holdout"]:
    rw = eval_set("RW", split)
    for m in available(REG_MODELS, split):
        z = eval_set(m, split)
        for H in HORIZONS:
            a, b = window_stats(z, H), window_stats(rw, H)
            lab = origin_labels(split, H, a["origins"])
            d = a["path"] - b["path"]
            if len(set(lab)) > 1:
                g, pg = gw_test(d, lab, H)
                gw_rows.append({"split": split, "model": m, "H": H, "GW stat": g, "p GW": pg})
            for r in REG:
                k = lab == r
                if k.sum() < 10:
                    continue
                rg_rows.append({"split": split, "model": m, "H": H, "rezim": r, "n": int(k.sum()),
                                "Theil U2": np.sqrt(a["path"][k].mean() / b["path"][k].mean()),
                                "DirAcc_cum (%)": np.mean(np.sign(a["Ch"][k]) == np.sign(a["C"][k])) * 100,
                                "P(naik) aktual (%)": np.mean(a["C"][k] > 0) * 100,
                                "p DM vs RW": dm_test(a["path"][k], b["path"][k], H)[1],
                                "p CW vs RW": cw_test(a["cw_path"][k], H)[1]})
rg_tab, gw_tab = pd.DataFrame(rg_rows), pd.DataFrame(gw_rows)
savetab(rg_tab.round(4), "T26_kinerja_per_rezim_horizon", index=False); savetab(gw_tab.round(4), "T27_giacomini_white_rezim", index=False)

for split in ["val", "holdout"]:
    t = rg_tab[(rg_tab["split"] == split) & (rg_tab["model"] == BEST_MODEL)].copy()
    if not len(t):
        continue
    t["cell"] = t["Theil U2"].round(3).astype(str) + t["p CW vs RW"].map(stars)
    print(f"\n[{split}] {BEST_MODEL}: Theil U2 per rezim × horizon (bintang = Clark-West vs RW)")
    display(t.pivot(index="rezim", columns="H", values="cell").reindex(REG))
print("Giacomini-White kondisional (p kecil = keunggulan vs RW berbeda antar rezim):")
display(gw_tab.pivot_table(index=["split", "model"], columns="H", values="p GW").round(3))

fig, axes = plt.subplots(2, 2, figsize=(15, 8))
for i, split in enumerate(["val", "holdout"]):
    t = rg_tab[(rg_tab["split"] == split) & (rg_tab["model"] == BEST_MODEL)]
    if not len(t):
        continue
    for j, (col, cm, ctr) in enumerate([("Theil U2", "RdYlGn_r", 1), ("DirAcc_cum (%)", "RdYlGn", 50)]):
        piv = t.pivot(index="rezim", columns="H", values=col).reindex(REG)
        sns.heatmap(piv, annot=True, fmt=".3f" if j == 0 else ".1f", cmap=cm, center=ctr, ax=axes[i, j])
        axes[i, j].set_title(f"{BEST_MODEL} – {col} – {split}")
fig.tight_layout(); save(fig, "M4_kinerja_rezim_horizon", FIGR); plt.show()


_log('12. Interpretabilitas (Explainable AI): VSN, attention, bobot modalitas — distratifikasi rezim × horizon')
# %% [markdown]
# ## 12. Interpretabilitas (Explainable AI): VSN, attention, bobot modalitas — distratifikasi rezim × horizon
# * **EF**: bobot VSN per variabel; importance horizon-spesifik = Σ_t attention(h, t) · VSN(t, v).
# * **IF**: massa attention TFT yang jatuh pada token tiap modalitas, per horizon.
# * **WF**: bobot modalitas α_m (attention), dibobot attention temporal per horizon; uji Kruskal-Wallis antar rezim.
# * **CMA**: porsi attention dari query **Teks** ke tiap modalitas key/value dan profil lag attention teks → sentimen.
# * **LF**: bobot kombinasi Bates-Granger per modalitas per split.
# * **Sentiment/Text Encoder**: bobot attention per entitas (berita entitas mana yang dibaca).
# * **Permutation importance** (semua fusion, holdout): kenaikan RMSE bila satu modalitas diacak (geser sirkular ≥ 2 tahun), dengan uji DM.

# %%
INTERP_FIELDS = ["vsn", "vsn_h", "att_lag", "att_mod_h", "alpha", "alpha_h", "cm_mass", "lag_sent", "beta_Sentimen", "beta_Teks"]
def interp_set(model, split):
    if split == "holdout":
        z = load_pred(model, "holdout"); return {k: z[k] for k in z if k in INTERP_FIELDS + ["origins"]}
    parts = []
    for i, k in enumerate(FOLDS_USED):
        z = load_pred(model, k); o = z["origins"]
        keep = o < dates.get_loc(SPLITS[FOLDS_USED[i + 1]]["pred_start"]) - 1 if i < len(FOLDS_USED) - 1 else np.ones(len(o), bool)
        parts.append({f: z[f][keep] for f in z if f in INTERP_FIELDS + ["origins"]})
    common = set.intersection(*[set(p) for p in parts])
    return {f: np.concatenate([p[f] for p in parts]) for f in common}

EF_COLS = sum((MODALITIES[m] for m in MAIN_MODS), []) + KNOWN
EF_MOD = np.array(sum(([m] * len(MODALITIES[m]) for m in MAIN_MODS), []) + ["Kalender"] * len(KNOWN))
def entity_of(c):
    for e in sorted(DOM + MACRO + ["MARKET"], key=len, reverse=True):
        if c == f"lr_{e}" or c.startswith(f"{e}_") or c in (f"sent_{e}", f"n_{e}", f"nv_{e}", f"hn_{e}", f"hnte_{e}") or c.startswith(f"txte_{e}_"):
            return e
    return None
EF_ENT = np.array([entity_of(c) for c in EF_COLS], dtype=object)

def by_regime(arr, split, H, origins):
    lab = origin_labels(split, H, origins)
    return {r: arr[lab == r].mean(0) for r in REG if (lab == r).sum() > 0}

# --- EF: modalitas & emiten dominan per rezim × horizon (keempat varian)
for split in ["val", "holdout"]:
    ef_all = []
    for var, v in VSHORT.items():
        m = f"TFT-{v}-EF"
        if not has_pred(m, "holdout"):
            continue
        I = interp_set(m, split)
        if "vsn_h" not in I:
            continue
        rows = []
        for j, H in enumerate(HORIZONS):
            for r, vv in by_regime(I["vsn_h"][:, j], split, H, I["origins"]).items():
                for mname in list(MAIN_MODS) + ["Kalender"]:
                    rows.append({"varian": var, "H": H, "rezim": r, "modalitas": mname, "bobot": vv[EF_MOD == mname].sum()})
                for e in DOM:
                    rows.append({"varian": var, "H": H, "rezim": r, "modalitas": f"entitas:{e}", "bobot": vv[EF_ENT == e].sum()})
        ef_imp = pd.DataFrame(rows); ef_all.append(ef_imp)
        fig, axes = plt.subplots(1, len(HORIZONS), figsize=(20, 3.6), sharey=True)
        for ax, H in zip(axes, HORIZONS):
            p = ef_imp[(ef_imp["H"] == H) & ~ef_imp["modalitas"].str.startswith("entitas")].pivot(index="modalitas", columns="rezim", values="bobot")
            sns.heatmap(p.reindex(columns=[r for r in REG if r in p]), annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax)
            ax.set_title(f"H+{H}"); ax.set_xlabel("")
        fig.suptitle(f"{m}: bobot VSN per modalitas (dibobot attention horizon) × rezim — {split}", y=1.04)
        fig.tight_layout(); save(fig, f"X1_vsn_modalitas_rezim_horizon_{split}_{v}", FIGR); plt.show()
        ent = ef_imp[ef_imp["modalitas"].str.startswith("entitas")].assign(emiten=lambda d: d["modalitas"].str[8:])
        ent = ent[ent["emiten"] != "IHSG"]
        top = ent.loc[ent.groupby(["H", "rezim"])["bobot"].idxmax()]
        print(f"[{split}] {m}: emiten paling dominan (total bobot VSN) per horizon × rezim:")
        display(top.pivot(index="rezim", columns="H", values="emiten").reindex([r for r in REG if r in set(top['rezim'])]))
        vt = pd.Series(I["vsn"].mean(0), index=EF_COLS).sort_values(ascending=False)
        print(f"[{split}] {m}: 15 variabel dengan bobot VSN rata-rata tertinggi:"); display(vt.head(15).round(4))
    if ef_all:
        ef_cat = savetab(pd.concat(ef_all).round(5), f"T28_vsn_ef_rezim_horizon_{split}", index=False)
        ent_t = ef_cat[ef_cat["modalitas"].str.startswith("entitas")]
        print(f"[{split}] Bobot VSN per entitas (rata-rata horizon) × rezim, per varian:")
        display(ent_t.assign(entitas=ent_t["modalitas"].str[8:]).groupby(["varian", "entitas", "rezim"])["bobot"].mean()
                .unstack().round(3))

# --- IF & WF: bobot modalitas per rezim (keempat varian)
for split in ["val", "holdout"]:
    rows = []
    for var, v in VSHORT.items():
        for fu, field in [("IF", "att_mod_h"), ("WF", "alpha_h")]:
            m = f"TFT-{v}-{fu}"
            if not has_pred(m, "holdout"):
                continue
            I = interp_set(m, split)
            if field not in I:
                continue
            for j, H in enumerate(HORIZONS):
                lab = origin_labels(split, H, I["origins"])
                A = I[field][:, j]
                A = A / A.sum(1, keepdims=True)
                for k_, mname in enumerate(MAIN_MODS):
                    g = [A[lab == r, k_] for r in REG if (lab == r).sum() > 5]
                    kw = stats.kruskal(*g).pvalue if len(g) > 1 else np.nan
                    for r in REG:
                        if (lab == r).sum():
                            rows.append({"varian": var, "fusion": fu, "H": H, "rezim": r, "modalitas": mname,
                                         "bobot": A[lab == r, k_].mean(), "KW p antar rezim": kw})
    if not rows:
        continue
    mw = pd.DataFrame(rows); savetab(mw.round(5), f"T29_bobot_modalitas_IF_WF_{split}", index=False)
    for var, v in VSHORT.items():
        if not len(mw[mw["varian"] == var]):
            continue
        fig, axes = plt.subplots(2, len(HORIZONS), figsize=(20, 6.5), sharey=True)
        for i, fu in enumerate(["IF", "WF"]):
            for ax, H in zip(axes[i], HORIZONS):
                p = mw[(mw["varian"] == var) & (mw["fusion"] == fu) & (mw["H"] == H)].pivot(index="modalitas", columns="rezim", values="bobot")
                if len(p):
                    sns.heatmap(p.reindex(index=MAIN_MODS, columns=[r for r in REG if r in p]), annot=True, fmt=".2f", cmap="Purples", cbar=False, ax=ax)
                ax.set_title(f"{fu} H+{H}", fontsize=9); ax.set_xlabel("")
        fig.suptitle(f"{var} — bobot modalitas: IF = massa attention TFT per modalitas; WF = bobot α (attention) — {split}", y=1.02)
        fig.tight_layout(); save(fig, f"X2_bobot_modalitas_IF_WF_{split}_{v}", FIGR); plt.show()

# --- CMA: attention lintas-modalitas (keempat varian)
cm_all = []
for var, v in VSHORT.items():
    m = f"TFT-{v}-CMA"
    if not has_pred(m, "holdout"):
        continue
    I = interp_set(m, "holdout")
    if "cm_mass" not in I:
        continue
    q_name = CMA_QUERY if CMA_QUERY in MAIN_MODS else "Sentimen"
    cm = pd.DataFrame(I["cm_mass"].mean(0), index=[q_name], columns=MAIN_MODS).drop(columns=q_name)
    cm_all.append(cm.rename_axis("query").reset_index().assign(varian=var))
    fig, axes = plt.subplots(1, 2, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    sns.heatmap(cm, annot=True, fmt=".3f", cmap="Oranges", ax=axes[0], cbar=False)
    axes[0].set_title(f"{m}: Q = {q_name}; porsi attention ke tiap modalitas K/V (jumlah = 1)")
    if "lag_sent" in I:
        axes[1].plot(I["lag_sent"][:, 0].mean(0), color="C1")
        axes[1].set_xlabel("lag (hari kerja) dari waktu query ke berita"); axes[1].set_ylabel("attention rata-rata")
        axes[1].set_title(f"{m}: seberapa lama sentimen diperhatikan oleh query {q_name}")
    else:
        axes[1].axis("off")
    fig.tight_layout(); save(fig, f"X3_cross_modal_attention_{v}", FIGR); plt.show()
if cm_all:
    t30 = pd.concat(cm_all); savetab(t30[["varian", "query"] + [c for c in MAIN_MODS if c in t30]].round(4), "T30_cross_modal_mass_holdout", index=False)

# --- LF: bobot Bates-Granger (keempat varian)
lf_all = []
for var, v in VSHORT.items():
    m = f"TFT-{v}-LF"
    w_ = {k: load_pred(m, k)["lf_w"] for k in ALL_KEYS if has_pred(m, k) and "lf_w" in load_pred(m, k)}
    if w_:
        lf_all.append(pd.DataFrame(w_, index=MAIN_MODS).T.rename_axis("split").reset_index().assign(varian=var))
if lf_all:
    lfw = pd.concat(lf_all)[["varian", "split"] + list(MAIN_MODS)]
    savetab(lfw.round(4), "T31_bobot_late_fusion", index=False); print("Bobot Late Fusion (Bates-Granger) per varian × split:"); display(lfw.round(3))

# --- Sentiment/Text Encoder: attention per token (keempat varian, fusion non-EF)
for enc in ["beta_Sentimen", "beta_Teks"]:
    rows = []
    for var, v in VSHORT.items():
        for fu in FUSIONS[1:]:
            m = f"TFT-{v}-{fu}"
            if not has_pred(m, "holdout"):
                continue
            I = interp_set(m, "holdout")
            if enc not in I:
                continue
            names = (SENT_ENT + ["AGREGAT"]) if enc == "beta_Sentimen" else ([f"SUMBER_{s_}" for s_ in TXT_SRC] + SENT_ENT)
            for r, vv in by_regime(I[enc], "holdout", 1, I["origins"]).items():
                rows += [{"varian": var, "fusion": fu, "rezim": r, "token": n, "bobot": w} for n, w in zip(names, vv)]
    if rows:
        bt = pd.DataFrame(rows); savetab(bt.round(5), f"T32_{enc}_holdout", index=False)
        p = bt.groupby(["token", "rezim"])["bobot"].mean().unstack()
        fig, ax = plt.subplots(figsize=(6, 7))
        sns.heatmap(p.reindex(columns=[r for r in REG if r in p]), annot=True, fmt=".3f", cmap="Greens", ax=ax)
        ax.set_title(f"{enc.replace('beta_', '')} Encoder: attention per token (rata-rata 16 model), holdout")
        fig.tight_layout(); save(fig, f"X4_{enc}", FIGR); plt.show()

# --- profil lag attention temporal TFT per horizon (model terbaik; LF tidak punya attention tunggal -> EF varian yang sama)
ATT_MODEL = BEST_MODEL if "att_lag" in load_pred(BEST_MODEL, "holdout") else f"TFT-{BEST_VAR.split('-')[1]}-EF"
I = interp_set(ATT_MODEL, "holdout")
if "att_lag" in I:
    fig, ax = plt.subplots(figsize=(10, 4))
    Lb = I["att_lag"].shape[-1]
    for j, H in enumerate(HORIZONS):
        prof = I["att_lag"][:, j].mean(0)[::-1]
        ax.plot(np.arange(Lb), prof / prof.sum(), label=f"H+{H}")
    ax.set_xlabel("lag dari titik asal (hari kerja, 0 = hari t)"); ax.set_ylabel("porsi attention")
    ax.set_title(f"{ATT_MODEL}: ke mana interpretable multi-head attention melihat, per horizon"); ax.legend()
    fig.tight_layout(); save(fig, "X5_profil_lag_attention", FIGR); plt.show()

_log('12.1 Permutation importance per modalitas (semua fusion, holdout)')
# %% [markdown]
# ### 12.1 Permutation importance per modalitas (semua fusion, holdout)

# %%
def dm_one_sided(l_perm, l_orig, h):
    """p-value satu sisi H1: loss setelah modalitas diacak > loss asli (modalitas berguna)."""
    st, p2 = dm_test(l_perm, l_orig, h)
    return np.nan if np.isnan(st) else (p2 / 2 if st > 0 else 1 - p2 / 2)
pi_rows = []
for m in TFT20:
    fu = m.split("-")[-1]
    if not has_pred(m, "holdout"):
        continue
    z = eval_set(m, "holdout")
    for mname in MAIN_MODS:
        if f"P_perm_{mname}" not in z:
            continue
        zp = dict(z, P=z[f"P_perm_{mname}"])
        for H in HORIZONS:
            a, b = window_stats(zp, H), window_stats(z, H)
            pi_rows.append({"model": m, "modalitas": mname, "H": H,
                            "ΔRMSE lintasan (%)": (np.sqrt(a["path"].mean() / b["path"].mean()) - 1) * 100,
                            "ΔRMSE kum (%)": (np.sqrt(a["cum"].mean() / b["cum"].mean()) - 1) * 100,
                            "p DM (permuted lebih buruk)": dm_one_sided(a["path"], b["path"], H)})
pi_tab = pd.DataFrame(pi_rows)
if len(pi_tab):
    savetab(pi_tab.round(5), "T33_permutation_importance", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    for ax, col in zip(axes, ["ΔRMSE lintasan (%)", "ΔRMSE kum (%)"]):
        p = pi_tab.groupby(["model", "modalitas"])[col].mean().unstack().reindex(index=[m for m in TFT20 if m in set(pi_tab["model"])], columns=MAIN_MODS)
        sns.heatmap(p, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
        ax.set_title(f"Permutation importance: {col}, rata-rata horizon (positif = modalitas berguna)")
    fig.tight_layout(); save(fig, "X6_permutation_importance", FIGR); plt.show()


_log('13. Backtesting (BAB III 3.10.5)')
# %% [markdown]
# ## 13. Backtesting (BAB III 3.10.5)
# Strategi *long/flat* (tanpa *short selling*, sesuai praktik investor ritel BEI): posisi di IHSG pada hari bursa berikutnya bila
# ramalan return kumulatif t+1..t+H > 0, selain itu kas. Biaya transaksi 0,15% beli dan 0,25% jual (termasuk pajak jual).
# Metrik: return kumulatif, return & volatilitas tahunan, Sharpe (rf = 0), Maximum Drawdown, hit rate, eksposur, jumlah transaksi.
# Uji: **Jobson-Korkie dengan koreksi Memmel** (H0: Sharpe strategi = Sharpe *buy & hold*).

# %%
COST_BUY, COST_SELL = 0.0015, 0.0025
def next_trading_return(origins):
    nxt = np.full(len(origins), -1)
    tdi = np.where(td)[0]
    j = np.searchsorted(tdi, origins + 1)
    ok = j < len(tdi)
    nxt[ok] = tdi[j[ok]]
    return nxt

def backtest(z, H, y=None):
    o = z["origins"]; keep = td[o]
    o = o[keep]
    idx = o[:, None] + 1 + np.arange(H)[None, :]                     # kalender bursa ke depan = known future input
    tdm = np.where(idx < len(td), td[np.minimum(idx, len(td) - 1)], True)
    Ch = (z["P"][keep, :H] * tdm).sum(1)
    j = next_trading_return(o); ok = j >= 0
    o, Ch, j = o[ok], Ch[ok], j[ok]
    r = np.nan_to_num((y_all if y is None else y)[j]); pos = (Ch > 0).astype(float)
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

bt_rows, curves = [], {}
for split in ["val", "holdout"]:
    for m in available([x for x in MAIN_MODELS if x != "RW"], split):
        z = eval_set(m, split)
        for H in HORIZONS:
            s, bh, pos = backtest(z, H)
            jk, pjk = jk_memmel(s.values, bh.values)
            row = {"split": split, "model": m, "H": H, **perf(s), "Eksposur (%)": pos.mean() * 100,
                   "Transaksi": int(np.abs(np.diff(np.r_[0, pos])).sum()),
                   "Hit rate (%)": np.mean((pos > 0) == (bh.values > 0)) * 100, "JK-Memmel z": jk, "p Sharpe ≠ B&H": pjk}
            bt_rows.append(row); curves[(split, m, H)] = s
        curves[(split, "Buy&Hold", 0)] = bh
    bh_perf = perf(curves[(split, "Buy&Hold", 0)])
    bt_rows.append({"split": split, "model": "Buy&Hold", "H": 0, **bh_perf, "Eksposur (%)": 100.0})
bt_tab = pd.DataFrame(bt_rows)
savetab(bt_tab.round(4), "T34_backtest", index=False)
for split in ["val", "holdout"]:
    t = bt_tab[bt_tab["split"] == split]
    print(f"\n[{split}] Sharpe strategi per horizon sinyal (Buy & Hold = {t[t['model'] == 'Buy&Hold']['Sharpe'].iloc[0]:.3f}); bintang = beda signifikan dari B&H")
    t = t[t["model"] != "Buy&Hold"].copy(); t["cell"] = t["Sharpe"].round(3).astype(str) + t["p Sharpe ≠ B&H"].map(stars)
    display(t.pivot(index="model", columns="H", values="cell"))

fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
for ax, split in zip(axes, ["val", "holdout"]):
    bh = curves[(split, "Buy&Hold", 0)]
    ax.plot(np.exp(bh.cumsum()), color="k", lw=1.5, label="Buy & Hold")
    for H in [1, 22, 130]:
        if (split, BEST_MODEL, H) in curves:
            ax.plot(np.exp(curves[(split, BEST_MODEL, H)].cumsum()), lw=1, label=f"{BEST_MODEL} sinyal H+{H}")
    ax.set_title(f"Kurva ekuitas ({split}), setelah biaya transaksi"); ax.legend(fontsize=8)
fig.tight_layout(); save(fig, "B1_equity_curve", FIGR); plt.show()

_log('13.2 Simulasi jual beli saham per emiten')
# %% [markdown]
# ### 13.2 Simulasi jual beli saham per emiten
# Aturan sama dengan 13.1, tetapi aset yang dibeli dan dijual adalah **saham emiten itu sendiri**, bukan IHSG: pegang saham pada hari
# bursa berikutnya bila ramalan return kumulatif emiten t+1..t+H > 0, selain itu kas. Biaya 0,15% beli dan 0,25% jual, uji Sharpe
# Jobson-Korkie-Memmel terhadap beli-lalu-tahan saham yang sama. Sinyal dari keempat pendekatan (TopDown, TopDown-Rezim, Individual,
# Global); pendekatan terbaik per emiten adalah yang Theil U2 rata-rata 6 horizonnya terkecil di T24. Tidak ada pelatihan ulang:
# semua sinyal diambil dari prediksi emiten yang sudah tersimpan.

# %%
EM_APPROACH = ["TopDown", "TopDown-Rezim", "Individual", "Global"]
EM_BEST = (em_tab[em_tab["pendekatan"].isin(EM_APPROACH)].groupby(["emiten", "pendekatan"])["TheilU2"].mean().reset_index()
           .sort_values("TheilU2").drop_duplicates("emiten").set_index("emiten")["pendekatan"].to_dict())
em_bt_rows, em_curves = [], {}
for split in ["val", "holdout"]:
    for e in EM_RUN:
        y_e = np.where(LISTED[e], TARGETS[e], 0.0)
        bh_e = None
        for a in available(EM_APPROACH, split, e):
            z = eval_set(a, split, e)
            for H in HORIZONS:
                s, bh, pos = backtest(z, H, y_e)
                if bh_e is None or len(bh) > len(bh_e):
                    bh_e = bh
                jk, pjk = jk_memmel(s.values, bh.values)
                em_bt_rows.append({"split": split, "emiten": e, "pendekatan": a, "terbaik": a == EM_BEST.get(e), "H": H, **perf(s),
                                   "Eksposur (%)": pos.mean() * 100, "Transaksi": int(np.abs(np.diff(np.r_[0, pos])).sum()),
                                   "Hit rate (%)": np.mean((pos > 0) == (bh.values > 0)) * 100, "JK-Memmel z": jk, "p Sharpe ≠ B&H": pjk})
                em_curves[(split, e, a, H)] = s
        if bh_e is not None:
            em_bt_rows.append({"split": split, "emiten": e, "pendekatan": "Buy&Hold", "terbaik": False, "H": 0, **perf(bh_e), "Eksposur (%)": 100.0})
            em_curves[(split, e, "Buy&Hold", 0)] = bh_e
em_bt = pd.DataFrame(em_bt_rows)
savetab(em_bt.round(4), "T34b_backtest_emiten", index=False)

em_ring = []
for (split, e), g in em_bt.groupby(["split", "emiten"], sort=False):
    b = g[g["pendekatan"] == "Buy&Hold"].iloc[0]; x = g[g["terbaik"]].sort_values("Sharpe", ascending=False)
    if x.empty:
        continue
    t = x.iloc[0]
    em_ring.append({"split": split, "emiten": e, "pendekatan terbaik": t["pendekatan"], "sinyal terbaik (H)": int(t["H"]),
                    "Return strategi (%)": t["Return kumulatif (%)"], "Return beli-tahan (%)": b["Return kumulatif (%)"],
                    "Sharpe strategi": t["Sharpe"], "Sharpe beli-tahan": b["Sharpe"], "MDD strategi (%)": t["MDD (%)"],
                    "MDD beli-tahan (%)": b["MDD (%)"], "Transaksi": t["Transaksi"], "p Sharpe ≠ B&H": t["p Sharpe ≠ B&H"],
                    "Sinyal signifikan (dari 6)": int((g[g["terbaik"]]["p Sharpe ≠ B&H"] < .05).sum())})
em_ring = pd.DataFrame(em_ring)
savetab(em_ring.round(4), "T34c_backtest_emiten_ringkas", index=False)

kv = []
for e in EM_RUN:
    for (sp, e_, a, H), s in em_curves.items():
        if sp == "holdout" and e_ == e and (a == EM_BEST.get(e) or a == "Buy&Hold"):
            kv.append(pd.DataFrame({"tanggal": s.index, "emiten": e, "seri": "Beli lalu tahan" if a == "Buy&Hold" else f"Sinyal H+{H}",
                                    "nilai": np.exp(s.cumsum()).values}))
if kv:
    savetab(pd.concat(kv).round({"nilai": 5}), "T34d_kurva_emiten", index=False)

for split in ["val", "holdout"]:
    r = em_ring[em_ring["split"] == split]
    if r.empty:
        continue
    nb = em_bt[(em_bt["split"] == split) & (em_bt["pendekatan"] != "Buy&Hold")]
    print(f"\n[{split}] simulasi jual beli saham per emiten, pendekatan terbaik, sinyal dengan Sharpe tertinggi "
          f"(signifikan beda dari beli-lalu-tahan: {(nb['p Sharpe ≠ B&H'] < .05).sum()} dari {len(nb)} kombinasi)")
    display(r.drop(columns="split").set_index("emiten").round(3))

# %%
r = em_ring[em_ring["split"] == "holdout"].set_index("emiten")
if len(r):
    nc = 4; nr = int(np.ceil(len(r) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(16, 3.2 * nr), squeeze=False)
    for ax, (e, t) in zip(axes.ravel(), r.iterrows()):
        bh = em_curves[("holdout", e, "Buy&Hold", 0)]; s = em_curves[("holdout", e, t["pendekatan terbaik"], int(t["sinyal terbaik (H)"]))]
        ax.plot(np.exp(bh.cumsum()), color="k", lw=1.2, label="Beli lalu tahan")
        ax.plot(np.exp(s.cumsum()), lw=1.2, label=f"{t['pendekatan terbaik']} H+{int(t['sinyal terbaik (H)'])}")
        ax.set_title(f"{e}  (p JKM {t['p Sharpe ≠ B&H']:.3f})", fontsize=10); ax.legend(fontsize=7); ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(r):]:
        ax.axis("off")
    fig.suptitle("Simulasi jual beli saham per emiten (data uji), setelah biaya transaksi", y=1.0)
    fig.tight_layout(); save(fig, "B2_equity_emiten", FIGR); plt.show()


_log('14. Ringkasan Temuan (dihasilkan otomatis dari tabel di atas)')
# %% [markdown]
# ## 14. Ringkasan Temuan (dihasilkan otomatis dari tabel di atas)
# Sel ini membaca ulang tabel hasil dan menuliskan temuan utama. Jalankan ulang setelah pelatihan `FULL` selesai.

# %%
def fmt_p(p):
    return "n/a" if pd.isna(p) else f"{p:.3f}"
F = []
for split, nm in [("val", "OOS validasi"), ("holdout", "holdout")]:
    t = MET[split][MET[split]["model"] != "RW"]
    for H in HORIZONS:
        b = t[t["H"] == H].sort_values("RMSE").iloc[0]
        cw = vs_rw[(vs_rw["split"] == split) & (vs_rw["model"] == b["model"]) & (vs_rw["H"] == H)]["p CW lintasan"]
        F.append(f"[{nm}] H+{H}: model RMSE terendah = {b['model']} (Theil U2 {b['TheilU2']:.4f}; Clark-West vs RW p = "
                 f"{fmt_p(cw.iloc[0] if len(cw) else np.nan)}; DirAcc kumulatif {b['DirAcc_cum']:.1f}%)")
sig = vs_rw[(vs_rw["p CW lintasan"] < 0.05) & (vs_rw["MSE rasio lintasan"] < 1)]
F.append(f"Kombinasi (model, horizon, split) yang signifikan lebih baik dari random walk (CW 5%, MSE < RW): {len(sig)} dari {len(vs_rw)}.")
if len(abl_tab):
    imp = abl_tab[(abl_tab["split"] == "holdout") & (abl_tab["p CW"] < 0.05) & (abl_tab["ΔRMSE kumulatif (%)"] < 0)]
    F.append("Penambahan fitur yang memperbaiki ramalan kumulatif secara signifikan (holdout): " +
             (", ".join(f"{r['dari']}→{r['ke']} H+{r['H']}" for _, r in imp.iterrows()) or "tidak ada"))
if len(fu_tab):
    fb = fu_tab[fu_tab["split"] == "holdout"].groupby("fusion")["ΔRMSE lintasan vs EF (%)"].mean().sort_values()   # rata-rata 4 varian
    F.append("Rata-rata ΔRMSE lintasan strategi fusion vs Early Fusion (holdout, negatif = lebih baik): " +
             ", ".join(f"{k} {v:+.3f}%" for k, v in fb.items()))
F.append(f"Model TFT terbaik (OOS validasi): {BEST_MODEL}.")
if len(scl_tab):
    h = scl_tab[scl_tab["split"] == "holdout"]
    F.append(f"Scaler (holdout): {MAIN_SCALER} lebih baik pada {int((h['DM lintasan'] < 0).sum())}/{len(h)} kombinasi model×horizon; "
             f"beda signifikan (DM 5%) pada {int((h['p DM lintasan'] < 0.05).sum())} kombinasi.")
if len(grid_tab):
    gb = grid_tab[grid_tab["split"] == "holdout"].groupby(["varian", "fusion"])["TheilU2"].mean().idxmin()
    F.append(f"Kombinasi varian × fusion terbaik di holdout (Theil U2 rata-rata): {gb[0]} + {gb[1]}.")
if len(em_mcs):
    s_ = (em_mcs.assign(i=em_mcs["MCS p"] >= .1).groupby("pendekatan")["i"].mean() * 100).sort_values(ascending=False)
    F.append("Persentase (emiten × horizon) di mana pendekatan termasuk MCS 90%: " + ", ".join(f"{k} {v:.0f}%" for k, v in s_.items()))
if len(gw_tab):
    g = gw_tab[(gw_tab["model"] == BEST_MODEL) & (gw_tab["p GW"] < 0.05)]
    F.append(f"Giacomini-White {BEST_MODEL} vs RW (H0: selisih galat = 0 di setiap rezim) ditolak (5%) pada: " +
             (", ".join(f"{r['split']} H+{r['H']}" for _, r in g.iterrows()) or "tidak ada horizon"))
b = bt_tab[(bt_tab["split"] == "holdout") & (bt_tab["model"] != "Buy&Hold")].sort_values("Sharpe", ascending=False).iloc[0]
bh = bt_tab[(bt_tab["split"] == "holdout") & (bt_tab["model"] == "Buy&Hold")].iloc[0]
F.append(f"Backtest holdout: strategi Sharpe tertinggi = {b['model']} sinyal H+{int(b['H'])} (Sharpe {b['Sharpe']:.2f}, MDD {b['MDD (%)']:.1f}%) "
         f"vs Buy & Hold (Sharpe {bh['Sharpe']:.2f}, MDD {bh['MDD (%)']:.1f}%); p JK-Memmel = {fmt_p(b['p Sharpe ≠ B&H'])}.")
ihsg_vr = vr[(vr["Variabel"] == "IHSG")]
F.append("Variance ratio IHSG: " + ", ".join(f"q={int(r['q'])}: VR={r['VR']:.2f} (p={r['p']:.3f})" for _, r in ihsg_vr.iterrows()))
F.append(f"Ljung-Box(10) return IHSG p = {wn.loc['IHSG', 'LB(10) p']:.3f}; ARCH-LM p = {wn.loc['IHSG', 'ARCH-LM(5) p']:.3g}; "
         f"BDS m=2 p = {wn.loc['IHSG', 'BDS m=2 p']:.3g}.")
if MODE == "SMOKE":
    F.insert(0, "PERINGATAN: MODE SMOKE — angka di bawah hanya uji jalan, bukan hasil penelitian.")
print("\n".join(f"• {x}" for x in F))
open(RES / "ringkasan_temuan.txt", "w").write("\n".join(F))

_log('15. Catatan untuk Revisi BAB III (perubahan metodologi di notebook ini)')
# %% [markdown]
# ## 15. Catatan untuk Revisi BAB III (perubahan metodologi di notebook ini)
# 1. **3.3/3.4 Sentimen & teks** – fitur sentimen kini: skor net sentiment, jumlah berita, *has_news*, *abnormal news volume*, sentimen agregat
#    emiten/makro, EMA sentimen pasar. Ditambah **modalitas Teks** (embedding *full_text* multibahasa, agregasi harian per sumber & per
#    entitas, PCA di-fit per fold). Pada fusion non-early, sentimen dan teks diubah menjadi **vektor per hari** oleh
#    *Sentiment Encoder* / *Text Encoder* berbasis multi-head attention level entitas.
# 2. **3.7 Indikator teknikal** – parameter Tabel 3.8 tetap; default dinyatakan relatif terhadap harga (jarak ke SMA/EMA,
#    MACD/harga, RSI terpusat, %B & lebar Bollinger) agar stasioner. Versi level lama tersedia lewat `TECH_FORM`.
# 3. **3.6 Rezim pasar** – HMM H+1 identik dengan BAB III (log-VIX lag-1, 3 state, diag) dan tetap menjadi dasar Gambar 3.7;
#    ditambah HMM **per horizon** (input dirata-rata pada jendela H) dan semua HMM **di-fit ulang per fold** (hanya data latih),
#    label dengan *forward filtering*. Fitur rezim = dummy one-hot per horizon (`REGIME_FEAT`). Label Bullish/Bearish H ≥ 5 memakai
#    skor z(return) − z(VIX). (Gambar 3.7 menyebut Bearish biru, kode memakai kuning.)
# 3b. **3.4.3 Scaling** – RobustScaler (skema utama) dan StandardScaler dibandingkan pada 5 fusion + 4 baseline RNN dengan uji DM;
#    nilai ekstrem tidak dipotong (`CLIP = None`).
# 4. **Subbab baru 3.9.x – Strategi fusion multimodal**: EF, IF, LF, CMA, WF seperti tabel di Bagian 6, semuanya kompatibel dengan
#    varian LSTM/BiLSTM/GRU/BiGRU; ablasi Tabel 3.12 ditambah S3a/S3b (dan S3c/S5 bila teks tersedia). Jumlah fitur pada Tabel 3.12
#    sebaiknya ditulis sebagai jumlah *kelompok*, bukan jumlah kolom.
# 5. **3.10.4 Evaluasi** – selain metrik lintasan harian, dilaporkan metrik **return kumulatif** per horizon dan R²_OS terhadap
#    rata-rata historis; OOS validasi digabung tanpa duplikasi origin. Uji statistik diperluas: DM-HLN (semua horizon, bukan hanya
#    jangka panjang), Clark-West, Pesaran-Timmermann, MCS, SPA, Giacomini-White per rezim, Mincer-Zarnowitz, encompassing,
#    diagnostik galat, Kupiec/Christoffersen; uji data: Ljung-Box, ARCH-LM, BDS, Variance Ratio per horizon, runs, Granger HAC,
#    event study sentimen, Engle-Granger, stabilitas beta antar rezim.
# 6. **Eksperimen per emiten** – TopDown (beta CAPM, juga beta per rezim) vs model Individual vs model Global (static covariate ID
#    emiten — inilah yang sesuai dengan Tabel 3.6; model IHSG sendiri hanya punya satu deret).
# 7. **3.9.1 ARIMA** – karena target sudah log-return (stasioner menurut ADF/PP/KPSS), d = 0; ordo (p, q) dipilih dengan AIC.
# 8. **3.10.5 Backtest** – long/flat dengan biaya 0,15% beli / 0,25% jual, uji Sharpe Jobson-Korkie-Memmel; selain sinyal IHSG
#    (T34), simulasi jual beli saham per emiten memakai ramalan emiten itu sendiri (T34b–T34d).
# 9. Keterbatasan inferensi horizon panjang: dengan jendela tumpang tindih, sampel efektif ≈ n/H (holdout H+260 ≈ 1–2 jendela
#    independen), sehingga signifikansi H+130/H+260 harus dibaca sebagai indikatif.

_log("SELESAI — buka notebook lalu Run All untuk melihat seluruh tabel & grafik dari cache")
