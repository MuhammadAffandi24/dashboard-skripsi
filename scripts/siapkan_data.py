#!/usr/bin/env python3
"""Mengubah hasil penelitian (tabel CSV, parquet, npz) menjadi JSON untuk dashboard Next.js.

    SUMBER_DATA=../sumber python scripts/siapkan_data.py

Folder sumber berisi: tables/*.csv, harga.parquet, prediksi.parquet, jalur_ihsg/*.npz + kalender.json
(isi folder dashboard/data dari versi Streamlit). Hasil ditulis ke data/ dan public/data/.
Semua kalimat insight dibentuk di sini dari hasil uji, supaya angka di dashboard selalu sama dengan tabel.
"""
import json, sys, math
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logika import *  # noqa

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
PUB = ROOT / "public" / "data"
for d in (OUT, PUB / "pred", PUB / "jalur"):
    d.mkdir(parents=True, exist_ok=True)
SPLITS = ["holdout", "val"]


def bersih(x):
    if isinstance(x, dict):
        return {str(k): bersih(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [bersih(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if (x is None or math.isnan(x) or math.isinf(x)) else round(float(x), 6)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    return x


def simpan(nama, obj, pub=False):
    f = (PUB if pub else OUT) / f"{nama}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(bersih(obj), ensure_ascii=False, separators=(",", ":")))
    return f


def tabel(df, kolom):
    """kolom: list of (key, label, fmt). Hasil: {cols, rows} untuk komponen DataTable."""
    return {"cols": [{"key": k, "label": l, "fmt": f} for k, l, f in kolom],
            "rows": [[r[k] for k, _, _ in kolom] for _, r in df.iterrows()]}


def hlab(h):
    return H_LABEL[h]


t13 = tab("T13f_akurasi_semua_model")
R = ringkasan_emiten()

# ====================================================================== meta
simpan("meta", {"horizons": HORIZONS, "hLabel": {str(k): v for k, v in H_LABEL.items()}, "emiten": EMITEN, "nama": NAMA,
                "sektor": SEKTOR, "pendekatan": PENDEKATAN, "pendDesk": PEND_DESK, "fusionDesk": FUSION_DESK, "rezim": REZIM})

# ====================================================================== ringkasan
ho = t13[t13.split == "holdout"]
u = ho.groupby("model").TheilU2.mean().sort_values()
tft = u[u.index.str.startswith("TFT-")]
best = tft.index[0]
val_best = tab("T13e_peringkat_20_model_val").model.iloc[0]
t16, t14, t40 = tab("T16_model_confidence_set"), tab("T14_uji_vs_random_walk"), tab("T40_granger_antar_emiten")
m260 = sorted(t16[(t16.split == "holdout") & (t16.loss == "path") & (t16.H == 260) & (t16["dalam MCS 90%"])].model)
c260 = sorted(t16[(t16.split == "holdout") & (t16.loss == "cum") & (t16.H == 260) & (t16["dalam MCS 90%"])].model)
x = t14[(t14.split == "holdout") & t14.model.str.startswith("TFT-")]
cw = int((x["p CW lintasan"] < .05).sum()); dm = int(((x["p DM lintasan"] < .05) & (x["MSE rasio lintasan"] < 1)).sum())
lf = tab("T19_signifikansi_fusion_vs_EF"); lf = lf[(lf.split == "holdout") & (lf.fusion == "LF")]
lf_low = int((lf["ΔRMSE lintasan vs EF (%)"] < 0).sum()); lf_bad = int(((lf["p DM lintasan"] < .05) & (lf["ΔRMSE lintasan vs EF (%)"] > 0)).sum())
t06 = tab("T06_white_noise_arch_bds")
n_glob = int((R["Pendekatan terbaik"] == "Global").sum())
n_sendiri = int((R["Rekomendasi pemodelan"] == "Perlu model sendiri").sum())
n_beta = int((R["Wald p (β sama)"] < .05).sum())
temuan = [
    f"**IHSG sulit dikalahkan tebakan sederhana.** Model terbaik di data uji, {best}, hanya sedikit lebih akurat daripada random walk "
    f"(Theil U2 {idn(tft.iloc[0], 4)}). Dari {len(x)} kombinasi model TFT dan horizon, {cw} signifikan lebih akurat menurut uji Clark-West "
    f"dan {dm} menurut uji Diebold-Mariano. Ini konsisten dengan pasar yang mendekati efisien bentuk lemah.",
    f"**Return IHSG bukan white noise, tapi arah hariannya tetap acak.** Uji Ljung-Box menemukan pola (p {fmt_p(t06.set_index('Variabel').loc['IHSG', 'LB(10) p'])}), "
    f"sementara uji Runs tidak (p {fmt_p(t06.set_index('Variabel').loc['IHSG', 'Runs p'])}). Ada yang bisa dipelajari model, tetapi ruangnya sempit.",
    f"**Keunggulan model muncul di horizon panjang.** Pada H+260 hanya {len(m260)} model yang tersisa di himpunan model terbaik (MCS 90%): "
    f"{', '.join(m260)}. Random walk, ARIMA, dan RNN biasa tersingkir. Ini diukur dari jalur return harian sampai hari ke-260. "
    f"Kalau yang diukur hanya harga tepat di hari ke-260, {', '.join(sorted(m for m in c260 if not m.startswith('TFT-')))} masih bertahan di himpunan terbaik, "
    f"jadi keunggulan itu belum berarti ramalan harga setahun lagi lebih tepat.",
    f"**Late Fusion paling aman.** Dibanding Early Fusion pada encoder yang sama, Late Fusion menurunkan error di {lf_low} dari {len(lf)} kombinasi "
    f"dan {'tidak pernah' if lf_bad == 0 else f'{lf_bad} kali'} signifikan lebih buruk.",
    f"**Model yang dipilih lewat validasi ({val_best}) bukan yang terbaik di data uji ({best}).** Selisihnya kecil, tapi ini pengingat bahwa "
    "peringkat model bisa berubah ketika kondisi pasar berubah.",
    f"**Untuk emiten, satu model global paling sering unggul.** Model global paling akurat untuk {n_glob} dari 14 emiten, dan {n_sendiri} emiten "
    "terbukti perlu model sendiri (ramalannya tidak cukup diturunkan dari IHSG).",
    f"**Kepekaan emiten terhadap IHSG tidak tetap.** Pada {n_beta} dari 14 emiten, beta berubah signifikan antara kondisi bullish, bearish, dan krisis.",
]
if not t40.empty:
    temuan.append(f"**Tidak ada emiten yang terbukti menggerakkan emiten lain di luar pengaruh IHSG.** Dari {len(t40)} pasangan, "
                  f"{int((t40['p Holm lag1..5'] < .05).sum())} yang signifikan setelah koreksi Holm. Emiten bergerak bersama karena faktor pasar yang sama.")
# grafik kecil: theil U2 per horizon untuk model terbaik vs RW
simpan("ringkasan", {
    "stat": [
        {"label": "Model TFT lebih akurat dari random walk", "nilai": f"{int((tft < 1).sum())} / {len(tft)}", "ket": "rata-rata 6 horizon, data uji"},
        {"label": "Theil U2 terbaik", "nilai": idn(tft.iloc[0], 4), "ket": f"{best}; 1 = sama dengan random walk"},
        {"label": "Emiten paling akurat dengan model global", "nilai": f"{n_glob} / {len(R)}", "ket": "dari 4 pendekatan"},
        {"label": "Beta emiten berubah antarrezim", "nilai": f"{n_beta} / {len(R)}", "ket": "uji Wald 5%"},
    ],
    "temuan": temuan, "best": best, "valBest": val_best,
    "u2Top": [{"model": m, "u2": float(v)} for m, v in u.drop("RW", errors="ignore").head(8).items()] + [{"model": "RW", "u2": 1.0}],
})

# ====================================================================== emiten: peta
peta = []
for _, r in R.iterrows():
    peta.append({"e": r.Emiten, "nama": r.Nama, "sektor": r.Sektor, "best": r["Pendekatan terbaik"], "u2": r["Theil U2 terbaik"],
                 "sendiri": r["Rekomendasi pemodelan"] == "Perlu model sendiri", "bBull": r["β Bullish"], "bBear": r["β Bearish"],
                 "bCris": r["β Crisis"], "betaBerubah": bool(r["Wald p (β sama)"] < .05), "pWald": r["Wald p (β sama)"],
                 "berita": r["Berita: efek signifikan"], "cw": r["Mengalahkan RW (CW, horizon)"]})
sendiri = R[R["Rekomendasi pemodelan"] == "Perlu model sendiri"].Emiten.tolist()
simpan("emiten_peta", {"rows": peta, "insight": [
    f"Emiten yang perlu model sendiri: **{', '.join(sendiri) or 'tidak ada'}**. Untuk emiten lain, ramalan IHSG dikali beta sudah sama baiknya dengan model khusus.",
    f"**{int((R['Theil U2 terbaik'] < 1).sum())} dari 14** emiten rata-rata lebih mudah diramal daripada random walk dengan pendekatan terbaiknya.",
    f"Harga **{int((R['Berita: efek signifikan'] != '–').sum())} emiten** bereaksi signifikan terhadap berita ekstrem; sisanya tidak.",
]})

# ====================================================================== emiten: profil per emiten
profil = {}
for e in EMITEN:
    rr = R.set_index("Emiten")
    if e not in rr.index:
        continue
    r = rr.loc[e]
    baik, buruk, dampak, berita, faktor = rincian_emiten(e)
    fk = faktor.copy()
    profil[e] = {
        "e": e, "nama": NAMA[e], "sektor": SEKTOR[e],
        "stat": [
            {"label": "Pendekatan paling akurat", "nilai": r["Pendekatan terbaik"], "ket": f"Theil U2 {idn(r['Theil U2 terbaik'], 4)}"},
            {"label": "Perlu model sendiri?", "nilai": "Ya" if r["Rekomendasi pemodelan"] == "Perlu model sendiri" else "Tidak", "ket": "dibanding TopDown, uji DM"},
            {"label": "Beta bullish / bearish / krisis", "nilai": f"{idn(r['β Bullish'])} / {idn(r['β Bearish'])} / {idn(r['β Crisis'])}",
             "ket": "berubah antarrezim" if r["Wald p (β sama)"] < .05 else "tidak berbeda signifikan"},
            {"label": "IHSG menjelaskan", "nilai": f"{idn(r['R² thd IHSG'] * 100, 0)}%", "ket": "variasi return harian (R²)"},
        ],
        "ringkasan": kalimat_insight(r), "baik": baik, "buruk": buruk, "dampak": dampak, "berita": berita,
        "faktor": tabel(fk, [("Faktor", "Faktor", "text"), ("Uji", "Uji", "text"), ("p", "p-value", "p"),
                             ("Signifikan?", "Signifikan", "yn"), ("Arah / dampak", "Arah atau dampak", "text"), ("Berlaku untuk", "Berlaku untuk", "text")]) if not fk.empty else None,
    }
simpan("emiten_profil", profil)

# ====================================================================== emiten & IHSG: prediksi (per target per horizon, public)
P = prediksi()
t24_u = tab("T24_emiten_pendekatan_holdout")
ringkas_pred = {}
for tgt in ["IHSG"] + EMITEN:
    d = P[P.target == tgt]
    ringkas_pred[tgt] = {}
    for H in HORIZONS:
        x = d[d.H == H]
        base = x.drop_duplicates("tanggal_target").sort_values("tanggal_target")
        dates = base.tanggal_target.dt.strftime("%Y-%m-%d").tolist()
        idx = {t: i for i, t in enumerate(dates)}
        out = {"dates": dates, "aktual": [None if pd.isna(v) else round(float(v), 2) for v in base.harga_aktual], "model": {}}
        err = []
        for m, g in x.groupby("model", observed=True):
            g = g.sort_values("tanggal_target")
            arr = [None] * len(dates); lo = [None] * len(dates); hi = [None] * len(dates)
            ph = g.harga_origin * np.exp(g.pred_cum)
            for t, v in zip(g.tanggal_target.dt.strftime("%Y-%m-%d"), ph):
                arr[idx[t]] = round(float(v), 2)
            band = H == 1 and g.q10.notna().any() and (g.q10 != 0).any()
            if band:
                for t, a, b_ in zip(g.tanggal_target.dt.strftime("%Y-%m-%d"), g.harga_origin * np.exp(g.q10), g.harga_origin * np.exp(g.q90)):
                    lo[idx[t]] = round(float(a), 2); hi[idx[t]] = round(float(b_), 2)
            out["model"][str(m)] = {"p": arr, **({"lo": lo, "hi": hi} if band else {})}
            z = g.dropna(subset=["aktual_cum"])
            if len(z):
                phz = z.harga_origin * np.exp(z.pred_cum)
                err.append({"model": str(m), "mape": float(np.mean(np.abs(phz / z.harga_aktual - 1)) * 100),
                            "poin": float(np.mean(np.abs(phz - z.harga_aktual))),
                            "arah": float(np.mean(np.sign(z.pred_cum) == np.sign(z.aktual_cum)) * 100) if str(m) != "RW" else None,
                            "n": int(len(z))})
        for r in err:
            if tgt == "IHSG":
                q = t13[(t13.split == "holdout") & (t13.model == r["model"]) & (t13.H == H)]
            else:
                q = t24_u[(t24_u.emiten == tgt) & (t24_u.pendekatan == r["model"]) & (t24_u.H == H)]
            r["u2"] = float(q.TheilU2.iloc[0]) if len(q) else None
        out["error"] = sorted(err, key=lambda r: (r["u2"] is None, r["u2"] if r["u2"] is not None else 9, r["mape"]))
        simpan(f"pred/{tgt}-H{H}", out, pub=True)
        ringkas_pred[tgt][H] = out["error"]

# ====================================================================== emiten: akurasi 4 pendekatan
t24, t25 = tab("T24_emiten_pendekatan_holdout"), tab("T25_emiten_mcs")
d = t24[t24.pendekatan.isin(PENDEKATAN)]
b = d.loc[d.groupby(["emiten", "H"]).TheilU2.idxmin()]
grid_best = {e: {str(int(r.H)): {"p": r.pendekatan, "u2": r.TheilU2} for r in b[b.emiten == e].itertuples()} for e in EMITEN}
cnt = b.pendekatan.value_counts().reindex(PENDEKATAN).fillna(0).astype(int)
g = t24[t24.pendekatan.isin(["Individual", "Global"])].copy()
g["status"] = np.where(g["p DM vs TopDown"] >= .05, 0, np.where(g["DM vs TopDown"] < 0, 1, -1))
vs_td = {a: {e: {str(int(r.H)): int(r.status) for r in g[(g.pendekatan == a) & (g.emiten == e)].itertuples()} for e in EMITEN} for a in ["Global", "Individual"]}
nb = g[g.status == 1].groupby("pendekatan").size(); nw = g[g.status == -1].groupby("pendekatan").size()
inc = (t25.assign(ok=t25["MCS p"] >= .10).groupby("pendekatan").ok.mean() * 100).sort_values(ascending=False)
top_model = [i for i in inc.index if i not in ("RW", "HM")][0]
detail = {}
for e in EMITEN:
    xx = t24[t24.emiten == e]
    lines = {m: {str(int(r.H)): r.TheilU2 for r in xx[xx.pendekatan == m].itertuples()} for m in ["RW", "HM"] + PENDEKATAN}
    mm = t25[t25.emiten == e]
    tb = xx[xx.pendekatan.isin(PENDEKATAN)].merge(mm, on=["H", "pendekatan"], how="left", suffixes=("", "_m")).sort_values(["H", "pendekatan"])
    detail[e] = {"lines": lines, "tabel": tabel(tb, [("pendekatan", "Pendekatan", "text"), ("H", "H+", "int"), ("TheilU2", "Theil U2", "num4"),
                                                     ("DirAcc_cum", "Arah tepat (%)", "num1"), ("p CW vs RW", "p vs random walk (CW)", "p"),
                                                     ("p DM vs TopDown", "p vs TopDown (DM)", "p"), ("MCS p", "p MCS (≥ 0,10 masuk)", "p")])}
simpan("emiten_akurasi", {
    "gridBest": grid_best, "vsTD": vs_td, "mcs": [{"p": k, "v": float(v)} for k, v in inc.items()], "detail": detail,
    "insightGrid": "Jumlah kombinasi emiten × horizon di mana tiap pendekatan paling akurat: "
                   + ", ".join(f"**{k} {v}**" for k, v in cnt.sort_values(ascending=False).items()) + f" (dari {len(b)}).",
    "insightTD": f"Global signifikan lebih baik di **{nb.get('Global', 0)}** kombinasi dan lebih buruk di **{nw.get('Global', 0)}**. "
                 f"Individual lebih baik di **{nb.get('Individual', 0)}** dan lebih buruk di **{nw.get('Individual', 0)}**. "
                 "Artinya, satu model global untuk semua emiten lebih aman daripada membuat model terpisah per emiten.",
    "insightMCS": (f"**{inc.index[0]}** paling sering masuk himpunan terbaik ({inc.iloc[0]:.0f}%). " if inc.index[0] in ("RW", "HM") else "")
                  + ("Ini wajar untuk saham individual karena pergerakan hariannya sebagian besar acak. " if inc.index[0] == "RW" else "")
                  + f"Di antara pendekatan yang benar-benar meramal, **{top_model}** paling sering masuk ({inc[top_model]:.0f}%).",
})

# ====================================================================== emiten: sensitivitas
t10 = tab("T10_kointegrasi_beta_rezim")
rows = []
for _, xx in t10.iterrows():
    bs = {r: xx[f"β {r}"] for r in REZIM}
    rows.append({"e": xx.Emiten, "sektor": SEKTOR.get(xx.Emiten, ""), "bBull": bs["Bullish"], "bBear": bs["Bearish"], "bCris": bs["Crisis"],
                 "peka": max(bs, key=bs.get), "tenang": min(bs, key=bs.get), "selisih": max(bs.values()) - min(bs.values()),
                 "berubah": bool(xx["Wald p (β sama)"] < .05), "pWald": xx["Wald p (β sama)"], "r2": xx["R² thd IHSG"] * 100,
                 "koint": xx["Kointegrasi?"]})
ch = [r for r in rows if r["berubah"]]
krisis = [r["e"] for r in ch if r["peka"] == "Crisis"]; tenang = [r["e"] for r in ch if r["tenang"] == "Crisis"]
simpan("emiten_sensitivitas", {"rows": rows, "insight": [
    f"Beta berubah signifikan pada **{len(ch)} dari {len(rows)}** emiten.",
    *([f"Saat krisis, **{', '.join(krisis)}** justru paling peka terhadap IHSG, jadi risiko ikut jatuhnya lebih besar."] if krisis else []),
    *([f"Sebaliknya **{', '.join(tenang)}** paling tenang saat krisis dan cenderung defensif."] if tenang else []),
    "Bagi regulator dan manajer risiko, satu angka beta tidak cukup untuk mengukur risiko pasar sebuah saham.",
]})

# ====================================================================== emiten: berita
t09, t28, t08 = tab("T09_event_study_sentimen"), tab("T28_vsn_ef_rezim_horizon_holdout"), tab("T08_granger_hac")
ev = {"positif": {}, "negatif": {}}
for _, r in t09.iterrows():
    em, jenis = r.Event.split(" ")[0], r.Event.split(" ")[1]
    if em not in EMITEN or jenis not in ev:
        continue
    ev[jenis][em] = {"n": int(r.n), "w": [{"car": r[f"CAR{w} (%)"], "p": r[f"p{w}"]} for w in ["[0,0]", "[1,1]", "[1,5]", "[1,22]"]]}
WLAB = ["hari berita", "besoknya", "5 hari", "22 hari"]
ins_ev = {}
for jenis, dd in ev.items():
    sig = [(e, WLAB[i], w["car"]) for e, v in dd.items() for i, w in enumerate(v["w"]) if w["p"] is not None and w["p"] < .05]
    if not sig:
        ins_ev[jenis] = f"Tidak ada reaksi harga yang signifikan setelah berita {jenis}."
    else:
        ins_ev[jenis] = ("Reaksi yang signifikan: " + "; ".join(f"**{e}** {c:+.2f}% ({w})" for e, w, c in sig) + ". "
                         + ("Berita positif yang diikuti return negatif bisa berarti kabar baik sudah lebih dulu masuk harga (buy the rumor, sell the news)."
                            if jenis == "positif" and any(c < 0 for _, _, c in sig) else ""))
gg = t08[t08["Variabel X"].isin([f"sent_{e}" for e in EMITEN])].copy()
gg["e"] = gg["Variabel X"].str[5:]
gg = gg.sort_values("X→IHSG p(lag1..5)")
gr_rows = [{"e": r.e, "p": r["X→IHSG p(lag1..5)"], "sig": bool(r["X→IHSG p(lag1..5)"] < .05),
            "arah": "sentimen naik, IHSG ikut naik" if r["jumlah koef lag1..5"] > 0 else "sentimen naik, IHSG turun",
            "pBalik": r["IHSG→X p(lag1..5)"]} for _, r in gg.iterrows()]
s_sig = [r["e"] for r in gr_rows if r["sig"]]
ent = t28[t28.modalitas.str.startswith("entitas:")].copy(); ent["e"] = ent.modalitas.str.split(":").str[1]
ent = ent[ent.e.isin(EMITEN)]
bobot = {}
for va in ["semua"] + sorted(ent.varian.unique()):
    z = ent if va == "semua" else ent[ent.varian == va]
    bobot[va] = {}
    for H in ["semua"] + HORIZONS:
        zz = z if H == "semua" else z[z.H == H]
        Z = zz.groupby(["e", "rezim"]).bobot.mean().unstack().reindex(index=EMITEN, columns=REZIM)
        bobot[va][str(H)] = [{"e": e, **{r: Z.loc[e, r] for r in REZIM}} for e in EMITEN]
Z = ent.groupby(["e", "rezim"]).bobot.mean().unstack()
up = (Z["Crisis"] - Z["Bullish"]).sort_values()
simpan("emiten_berita", {"event": ev, "wlab": WLAB, "insightEvent": ins_ev, "granger": gr_rows,
                         "insightGranger": f"Sentimen berita **{', '.join(s_sig)}** signifikan membantu meramal IHSG." if s_sig else
                         "Tidak ada sentimen emiten yang signifikan membantu meramal IHSG.",
                         "bobot": bobot, "varian": sorted(ent.varian.unique()),
                         "insightBobot": f"Saat krisis dibanding bullish, perhatian model ke berita paling naik pada **{', '.join(up.index[-3:][::-1])}** "
                                         f"dan paling turun pada **{', '.join(up.index[:3])}**. Bobot ini menggambarkan perhatian model, bukan bukti sebab-akibat."})

# ====================================================================== emiten: keterkaitan
t41, t42 = tab("T41_korelasi_return_emiten"), tab("T42_korelasi_sisa_emiten")
gr = {"p": {}, "pHolm": {}, "koef": {}}
for r in t40.itertuples(index=False):
    k = f"{r[t40.columns.get_loc('dari')]}>{r[t40.columns.get_loc('ke')]}"
for _, r in t40.iterrows():
    k = f"{r['dari']}>{r['ke']}"
    gr["p"][k] = r["p lag1..5"]; gr["pHolm"][k] = r["p Holm lag1..5"]; gr["koef"][k] = r["jumlah koef lag1..5"]
def mat(t):
    M = t.set_index(t.columns[0]).reindex(index=EMITEN, columns=EMITEN)
    return M.values.tolist()
M42 = t42.set_index(t42.columns[0]).reindex(index=EMITEN, columns=EMITEN)
pairs = sorted([(EMITEN[i], EMITEN[j], M42.iloc[i, j]) for i in range(14) for j in range(i + 1, 14)], key=lambda z: -z[2])[:5]
top15 = t40.sort_values("p lag1..5").head(10)
simpan("emiten_keterkaitan", {
    "granger": gr, "korelasi": mat(t41), "sisa": mat(t42),
    "insightGranger": f"Tanpa koreksi ada {int((t40['p lag1..5'] < .05).sum())} pasangan dengan p di bawah 0,05, kira-kira sebanyak yang diharapkan muncul "
                      f"karena kebetulan ({len(t40) * 0.05:.0f} dari {len(t40)}). **Setelah koreksi Holm, {int((t40['p Holm lag1..5'] < .05).sum())} pasangan "
                      "yang signifikan.** Tidak ada emiten big-cap yang terbukti bisa dipakai menebak emiten lain di luar gerak IHSG.",
    "insightSisa": "Setelah IHSG dikeluarkan, pasangan yang paling mirip: " + ", ".join(f"**{a}-{b_}** ({idn(v)})" for a, b_, v in pairs) + ". "
                   "Kemiripan ini datang dari sektor yang sama. Pasangan seperti ini memberi manfaat diversifikasi paling kecil bila dipegang bersamaan.",
    "top": tabel(top15, [("dari", "Dari", "text"), ("ke", "Ke", "text"), ("p lag1..5", "p", "p"), ("p Holm lag1..5", "p Holm", "p"),
                         ("jumlah koef lag1..5", "Jumlah koefisien", "num4")]),
})

# ====================================================================== IHSG: prediksi
t23 = tab("T23_kalibrasi_interval")
u_ho = u.to_dict()
kel = ho.drop_duplicates("model").set_index("model").kelompok.to_dict()
models_ihsg = [m for m in u.index if m in set(P[P.target == "IHSG"].model.astype(str))]
kal = {}
for r in t23[t23.split == "holdout"].itertuples():
    kal[r.model] = {"cak": getattr(r, "_5"), "kupiec": getattr(r, "_6")}
k0 = t23[(t23.split == "holdout") & (t23.model == models_ihsg[0])]
simpan("ihsg_prediksi", {"models": [{"m": m, "u2": u_ho[m], "kel": kel.get(m, "")} for m in models_ihsg], "valBest": val_best,
                         "kalibrasi": kal,
                         "insightKal": (f"Rentang P10 sampai P90 seharusnya memuat sekitar 80% nilai aktual. Untuk {models_ihsg[0]} di H+1, rentang itu memuat "
                                        f"**{idn(k0['cakupan H+1 (%)'].iloc[0], 1)}%** nilai aktual (uji Kupiec p {fmt_p(k0['Kupiec p'].iloc[0])}). "
                                        + ("Rentangnya sudah sesuai." if k0["Kupiec p"].iloc[0] >= .05 else "Rentangnya belum pas, jadi dibaca sebagai gambaran kasar ketidakpastian."))
                         if not k0.empty else ""})

# ====================================================================== IHSG: jalur (public, per model)
cal = kalender()
hrg = harga()
jm = []
for m in u.index:
    J = jalur(m)
    if J is None:
        continue
    sel = np.arange(0, len(J["origins"]), 5)
    o = J["origins"][sel]
    simpan(f"jalur/{m}", {"origins": [int(v) for v in o], "P": np.round(J["P"][sel] * 1e5).astype(int).tolist(),
                          "Q10": np.round(J["Q10"][sel] * 1e5).astype(int).tolist(), "Q90": np.round(J["Q90"][sel] * 1e5).astype(int).tolist()}, pub=True)
    jm.append({"m": m, "u2": u_ho[m]})
o_min = int(min(jalur(jm[0]["m"])["origins"])) - 200
simpan("ihsg_harian", {"start": o_min, "dates": [d.strftime("%Y-%m-%d") for d in cal[o_min:]],
                       "close": [None if pd.isna(v) else round(float(v), 2) for v in hrg["close_IHSG"].iloc[o_min:]],
                       "lr": [None if pd.isna(v) else round(float(v) * 1e5) for v in hrg["lr_IHSG"].iloc[o_min:]]}, pub=True)
simpan("ihsg_jalur", {"models": jm})

# ====================================================================== IHSG: perbandingan
perb = {}
for sp in SPLITS:
    A = t13[t13.split == sp]
    perb[sp] = [{"model": m, "kel": g_.kelompok.iloc[0],
                 **{met: {str(int(r.H)): getattr(r, met.replace(" ", "_").replace("(", "").replace(")", "").replace("%", ""), None) for r in []} for met in []},
                 "v": {met: {str(int(h)): v for h, v in g_.set_index("H")[met].items()} for met in ["TheilU2", "RMSE", "MAE", "MAPE harga (%)", "DirAcc_cum"]}}
                for m, g_ in A.groupby("model")]
simpan("ihsg_perbandingan", {"data": perb})

# ====================================================================== IHSG: uji statistik
t17, t15 = tab("T17_spa_vs_rw"), tab("T15_dm_pairwise_semua")
t15.columns = ["A", "B", "DM", "p", "split", "H"]
uji = {}
for sp in SPLITS:
    xx = t14[t14.split == sp]
    Zp = xx.pivot(index="model", columns="H", values="p CW lintasan"); Rr = xx.pivot(index="model", columns="H", values="MSE rasio lintasan")
    order = Rr.mean(axis=1).sort_values().index
    cwgrid = [{"model": m, "r": {str(h): Rr.loc[m, h] for h in Rr.columns}, "p": {str(h): Zp.loc[m, h] for h in Zp.columns}} for m in order]
    tt = xx[xx.model.str.startswith("TFT-")]
    mm = t16[(t16.split == sp) & (t16.loss == "path")]
    mcs = []
    for h in HORIZONS:
        ins = sorted(mm[(mm.H == h) & (mm["dalam MCS 90%"])].model)
        mcs.append({"h": h, "n": len(ins), "rw": "RW" in ins, "anggota": ins})
    out_rw = [hlab(r["h"]) for r in mcs if not r["rw"]]
    s = t17[t17.split == sp]
    yy = t15[t15.split == sp]
    dmp = {str(h): {f"{r.A}|{r.B}": [r.DM, r.p] for r in yy[yy.H == h].itertuples()} for h in HORIZONS}
    uji[sp] = {"cw": cwgrid,
               "insightCW": f"Dari {len(tt)} kombinasi model TFT × horizon, **{int((tt['p CW lintasan'] < .05).sum())}** signifikan mengalahkan random walk menurut Clark-West, "
                            f"dan **{int(((tt['p DM lintasan'] < .05) & (tt['MSE rasio lintasan'] < 1)).sum())}** menurut Diebold-Mariano. "
                            "Clark-West lebih peka karena dirancang untuk membandingkan model dengan pembanding yang lebih sederhana.",
               "mcs": mcs, "insightMCS": f"Random walk tersingkir dari himpunan terbaik pada **{', '.join(out_rw)}**." if out_rw else "Random walk selalu masuk himpunan terbaik.",
               "spa": tabel(s[s.loss == "path"], [("H", "Horizon (H+)", "int"), ("SPA p (lower)", "p lower", "p"), ("SPA p (consistent)", "p consistent", "p"), ("SPA p (upper)", "p upper", "p")]),
               "dm": dmp, "dmModels": sorted(set(yy.A))}
simpan("dm", {sp: {"dm": uji[sp].pop("dm"), "models": uji[sp].pop("dmModels")} for sp in SPLITS}, pub=True)
simpan("ihsg_uji", uji)

# ====================================================================== emiten: simulasi jual beli saham
t34b, t34c, t34d = tab("T34b_backtest_emiten"), tab("T34c_backtest_emiten_ringkas"), tab("T34d_kurva_emiten")
jb = {}
for sp in SPLITS:
    bb = t34b[t34b.split == sp]
    if bb.empty:
        continue
    bh = bb[bb.pendekatan == "Buy&Hold"].set_index("emiten")
    st = bb[bb.pendekatan != "Buy&Hold"].copy()
    st["bhS"] = st.emiten.map(bh.Sharpe); st["bhR"] = st.emiten.map(bh["Return kumulatif (%)"])
    st["unggul"] = st.Sharpe > st.bhS
    st["sigUp"] = (st["p Sharpe ≠ B&H"] < .05) & st.unggul; st["sigDn"] = (st["p Sharpe ≠ B&H"] < .05) & ~st.unggul
    tb = st[st.terbaik]
    rg = t34c[t34c.split == sp]
    sig1 = rg[rg["p Sharpe ≠ B&H"] < .05].emiten.tolist()
    per = {}
    for e in EMITEN:
        x = st[st.emiten == e]
        if x.empty:
            continue
        per[e] = {"best": str(x[x.terbaik].pendekatan.iloc[0]) if x.terbaik.any() else None,
                  "bh": {"ret": bh.loc[e, "Return kumulatif (%)"], "sharpe": bh.loc[e, "Sharpe"], "mdd": bh.loc[e, "MDD (%)"]},
                  "grid": {a_: {str(int(r.H)): {"ret": r["Return kumulatif (%)"], "sharpe": r.Sharpe, "mdd": r["MDD (%)"], "p": r["p Sharpe ≠ B&H"],
                                                "tx": int(r.Transaksi), "eks": r["Eksposur (%)"]} for _, r in x[x.pendekatan == a_].iterrows()}
                           for a_ in ["TopDown", "TopDown-Rezim", "Individual", "Global"] if (x.pendekatan == a_).any()}}
    n_t, n_a = len(tb), len(st)
    jb[sp] = {
        "stat": [
            {"label": "Sinyal pendekatan terbaik yang Sharpe-nya di atas beli lalu tahan", "nilai": f"{int(tb.unggul.sum())} / {n_t}", "ket": "pendekatan terbaik tiap emiten × 6 sinyal"},
            {"label": "Signifikan lebih baik", "nilai": f"{int(tb.sigUp.sum())} / {n_t}", "ket": "uji Jobson-Korkie-Memmel 5%"},
            {"label": "Signifikan lebih buruk", "nilai": f"{int(tb.sigDn.sum())} / {n_t}", "ket": "uji Jobson-Korkie-Memmel 5%"},
            {"label": "Semua pendekatan di atas beli lalu tahan", "nilai": f"{int(st.unggul.sum())} / {n_a}", "ket": "semua pendekatan × semua sinyal"},
        ],
        "ringkas": tabel(rg, [("emiten", "Emiten", "text"), ("pendekatan terbaik", "Pendekatan", "text"), ("sinyal terbaik (H)", "Sinyal H+", "int"),
                              ("Return strategi (%)", "Return strategi (%)", "num2"), ("Return beli-tahan (%)", "Return beli lalu tahan (%)", "num2"),
                              ("Sharpe strategi", "Sharpe strategi", "num3"), ("Sharpe beli-tahan", "Sharpe beli lalu tahan", "num3"),
                              ("MDD strategi (%)", "Turun terdalam strategi (%)", "num2"), ("MDD beli-tahan (%)", "Turun terdalam beli lalu tahan (%)", "num2"),
                              ("Transaksi", "Transaksi", "int"), ("p Sharpe ≠ B&H", "p JKM", "p")]),
        "per": per,
        "insight": [
            f"Dengan pendekatan terbaik tiap emiten, Sharpe strategi lebih tinggi daripada beli lalu tahan pada **{int(tb.unggul.sum())} dari {n_t}** sinyal, "
            f"kira-kira separuh. Yang signifikan lebih baik hanya **{int(tb.sigUp.sum())}**, signifikan lebih buruk **{int(tb.sigDn.sum())}**.",
            f"Kalau keempat pendekatan dihitung semua, strategi hanya unggul pada **{int(st.unggul.sum())} dari {n_a}** kombinasi. Pendekatan yang ramalannya "
            "kurang akurat cenderung menghasilkan keputusan jual beli yang lebih buruk.",
            f"Tabel per emiten di bawah memilih sinyal dengan Sharpe tertinggi setelah melihat data uji, jadi angkanya optimistis. Dari 14 emiten, "
            f"yang signifikan hanya **{', '.join(sig1) if sig1 else 'tidak ada'}**.",
            "Kesimpulannya, sinyal ramalan emiten belum terbukti memberi keuntungan yang konsisten setelah biaya. Ini sejalan dengan Theil U2 emiten yang umumnya "
            "belum di bawah 1.",
        ],
    }
simpan("jual_beli", jb)
kurva = {}
for e, g in t34d.groupby("emiten"):
    piv = g.pivot_table(index="tanggal", columns="seri", values="nilai").sort_index()
    kurva[e] = {"dates": [str(d)[:10] for d in piv.index], "seri": {c: [None if pd.isna(v) else round(float(v), 4) for v in piv[c]] for c in piv.columns}}
simpan("kurva_emiten", kurva, pub=True)

# ====================================================================== karakter data: white noise
t07, t01 = tab("T07_variance_ratio"), tab("T01_uji_unit_root")
wn_rows, vr_pola = [], {}
for v, g_ in t07.groupby("Variabel"):
    s = g_[g_.p < .05]
    if s.empty:
        vr_pola[v] = {"pola": "Acak", "q": ""}
    else:
        r0 = s.iloc[(s.p).argmin()]
        vr_pola[v] = {"pola": "Momentum" if r0.VR > 1 else "Mean reversion", "q": ", ".join(f"q={int(q)}" for q in s.q)}
for _, r in t06.iterrows():
    wn_rows.append({"v": r.Variabel, "lb10": r["LB(10) p"], "lb2": r["LB²(22) p"], "arch": r["ARCH-LM(5) p"], "bds": r["BDS m=2 p"],
                    "runs": r["Runs p"], "jb": r["JB p"], "wn": r["White noise (LB10)?"] == "Ya", **vr_pola.get(r.Variabel, {"pola": "–", "q": ""})})
em_wn = [r["v"] for r in wn_rows if r["wn"] and r["v"] != "IHSG"]
n_arch = sum(r["arch"] < .05 for r in wn_rows); n_bds = sum(r["bds"] < .05 for r in wn_rows); n_jb = sum(r["jb"] < .05 for r in wn_rows)
ih = next(r for r in wn_rows if r["v"] == "IHSG")
mr = [v for v, d_ in vr_pola.items() if d_["pola"] == "Mean reversion"]; mo = [v for v, d_ in vr_pola.items() if d_["pola"] == "Momentum"]
ur = t01[t01.Variabel.isin(["IHSG"] + EMITEN)]
simpan("white_noise", {
    "stat": [
        {"label": "Return IHSG white noise?", "nilai": "Tidak" if not ih["wn"] else "Ya", "ket": f"Ljung-Box lag 10, p {fmt_p(ih['lb10'])}"},
        {"label": "Emiten yang white noise", "nilai": f"{len(em_wn)} / 14", "ket": ", ".join(em_wn) or "tidak ada"},
        {"label": "Volatilitas berkelompok", "nilai": f"{n_arch} / {len(wn_rows)}", "ket": "ARCH-LM signifikan"},
        {"label": "Pola nonlinear", "nilai": f"{n_bds} / {len(wn_rows)}", "ket": "BDS signifikan"},
    ],
    "rows": wn_rows,
    "vr": [{"v": r.Variabel, "q": int(r.q), "vr": r.VR, "p": r.p} for r in t07.itertuples()],
    "unitRoot": tabel(ur, [("Variabel", "Variabel", "text"), ("ADF p (log level)", "ADF p level", "p"), ("KPSS p (log level)", "KPSS p level", "pn"),
                           ("ADF p (return)", "ADF p return", "p"), ("KPSS p (return)", "KPSS p return", "pn"),
                           ("Level stasioner?", "Level stasioner", "yn"), ("Return stasioner?", "Return stasioner", "yn")]),
    "insight": [
        f"**Return IHSG bukan white noise.** Ljung-Box menemukan autokorelasi (p {fmt_p(ih['lb10'])}), jadi masih ada pola dari masa lalu yang bisa dipelajari model.",
        f"**Tetapi arah naik-turun hariannya tetap acak.** Uji Runs tidak signifikan (p {fmt_p(ih['runs'])}) dan variance ratio IHSG tidak signifikan di semua q. "
        "Pola yang ada lemah, sehingga keunggulan model atas random walk juga tipis.",
        f"**Volatilitas berkelompok** pada {n_arch} dari {len(wn_rows)} variabel (ARCH-LM dan Ljung-Box kuadrat signifikan). Hari bergejolak cenderung diikuti hari bergejolak. "
        "Ini alasan model memakai rezim pasar dan memberi rentang P10 sampai P90, bukan satu angka saja.",
        f"**Ada pola nonlinear dan ekor tebal** pada {n_bds} variabel (BDS) dan {n_jb} variabel tidak normal (Jarque-Bera). Model linear seperti ARIMA tidak menangkap pola ini; "
        "itu alasan memakai Temporal Fusion Transformer.",
        f"**Karakter emiten berbeda-beda.** Mean reversion (cenderung berbalik arah): {', '.join(mr) or '–'}. Momentum (cenderung melanjutkan arah): {', '.join(mo) or '–'}. "
        "Perbedaan karakter ini sejalan dengan temuan bahwa sebagian emiten lebih akurat diramal dengan model sendiri.",
        f"**Semua return stasioner** (ADF, KPSS, dan PP), sementara harga dalam level tidak. Karena itu model meramal log-return, lalu diubah kembali menjadi harga.",
    ],
})

# ====================================================================== cara model bekerja: fusion
fus = {}
for sp in SPLITS:
    A = t13[t13.split == sp]
    G = A[A.model.str.match(r"^TFT-(LSTM|BiLSTM|GRU|BiGRU)-(EF|IF|LF|CMA|WF)$")]
    grid = {}
    for H in ["semua"] + HORIZONS:
        GG = G if H == "semua" else G[G.H == H]
        Z = GG.groupby(["varian", "fusion"]).TheilU2.mean().unstack().reindex(index=["TFT-LSTM", "TFT-BiLSTM", "TFT-GRU", "TFT-BiGRU"], columns=["EF", "IF", "LF", "CMA", "WF"])
        bv = Z.idxmin(axis=1); st_ = Z.stack(); bi = st_.idxmin()
        d1 = [f"{a.replace('TFT-', '')}-{b_}" for (a, b_), v in st_.items() if v < 1]
        grid[str(H)] = {"z": Z.values.tolist(),
                        "insight": "Fusion terbaik per encoder: " + ", ".join(f"**{v.replace('TFT-', '')} {f}**" for v, f in bv.items()) + ". "
                                   f"Kombinasi terbaik keseluruhan: **{bi[0]}-{bi[1]}** (U2 {idn(st_.min(), 4)}). "
                                   + (f"Kombinasi yang lebih akurat daripada random walk: {', '.join(d1)}." if d1 else "Belum ada kombinasi yang lebih akurat daripada random walk.")}
    t19 = tab("T19_signifikansi_fusion_vs_EF"); t19 = t19[t19.split == sp]
    s = t19.assign(a=t19["ΔRMSE lintasan vs EF (%)"] < 0, b=(t19["p DM lintasan"] < .05) & (t19["ΔRMSE lintasan vs EF (%)"] < 0),
                   c=(t19["p DM lintasan"] < .05) & (t19["ΔRMSE lintasan vs EF (%)"] > 0)).groupby("fusion")[["a", "b", "c"]].sum().reindex(["IF", "LF", "CMA", "WF"])
    aman = s[s.c == 0].index.tolist()
    t29 = tab(f"T29_bobot_modalitas_IF_WF_{sp}")
    wf = {}
    for va in sorted(t29.varian.unique()):
        w = t29[(t29.fusion == "WF") & (t29.varian == va)].groupby(["modalitas", "rezim"]).bobot.mean().unstack()
        wf[va] = [{"mod": k, **{r: w.loc[k, r] for r in REZIM if r in w}} for k in w.index]
    fus[sp] = {"grid": grid, "vsEF": [{"f": f, "turun": int(r.a), "baik": int(r.b), "buruk": int(r.c)} for f, r in s.iterrows()],
               "insightEF": f"**{s.a.idxmax()}** paling sering menurunkan error ({int(s.a.max())} dari {len(t19) // 4}). "
                            + (f"Fusion yang tidak pernah signifikan lebih buruk dari Early Fusion: **{', '.join(aman)}**." if aman else ""),
               "wf": wf, "nKomb": int(len(t19) // 4)}
t31, t30 = tab("T31_bobot_late_fusion"), tab("T30_cross_modal_mass_holdout")
lfw = t31.drop(columns="split").groupby("varian").mean().reindex(["TFT-LSTM", "TFT-BiLSTM", "TFT-GRU", "TFT-BiGRU"])
cma = t30.set_index("varian").drop(columns="query").reindex(["TFT-LSTM", "TFT-BiLSTM", "TFT-GRU", "TFT-BiGRU"])
cma_top = {v: cma.loc[v].idxmax() for v in cma.index}
simpan("model_fusion", {"split": fus, "lf": {"cols": list(lfw.columns), "rows": list(lfw.index), "z": lfw.values.tolist()},
                        "cma": {"cols": list(cma.columns), "rows": list(cma.index), "z": cma.values.tolist()},
                        "insightLF": "Bobot Late Fusion hampir rata di keenam modalitas (sekitar 1/6), jadi tidak ada satu modalitas yang mendominasi ramalan gabungan.",
                        "insightCMA": "Saat teks menjadi query, modalitas yang paling banyak diperhatikan: " + ", ".join(f"**{v.replace('TFT-', '')}** ke {m}" for v, m in cma_top.items())
                                      + ". Tiap encoder belajar menghubungkan berita dengan jenis data yang berbeda."})

# ====================================================================== cara model bekerja: modalitas
modal = {}
t18, t33 = tab("T18_signifikansi_ablasi"), tab("T33_permutation_importance")
for sp in SPLITS:
    abl, perm, grm = signifikansi_modalitas(sp)
    rows = []
    for mod in dict.fromkeys(abl.modalitas):
        g_ = abl[abl.modalitas == mod]
        nb_, nw_ = int(g_.n_baik.sum()), int(g_.n_buruk.sum())
        v = ("tidak berpengaruh signifikan" if nb_ == nw_ == 0 else "hampir tidak berpengaruh" if max(nb_, nw_) <= 1 else
             "lebih sering memperbaiki" if nb_ > nw_ else "lebih sering memperburuk" if nw_ > nb_ else "memperbaiki dan memperburuk sama sering")
        rows.append({"Modalitas": mod, "Langkah": g_.langkah.iloc[0], "Memperbaiki": nb_, "Memperburuk": nw_, "Kesimpulan": v,
                     "Memperbaiki pada": "; ".join(f"{r.varian.replace('TFT-', '')} {r.memperbaiki}" for r in g_.itertuples() if r.memperbaiki) or "–",
                     "Memperburuk pada": "; ".join(f"{r.varian.replace('TFT-', '')} {r.memperburuk}" for r in g_.itertuples() if r.memperburuk) or "–"})
    T = pd.DataFrame(rows)
    tk = abl[abl.modalitas == "Teks (ke model lengkap)"]
    bantu = [r.varian.replace("TFT-", "") for r in tk.itertuples() if r.n_baik > r.n_buruk]
    rusak = [r.varian.replace("TFT-", "") for r in tk.itertuples() if r.n_buruk > r.n_baik]
    pv = perm.assign(persen=perm.signifikan / perm.uji * 100).sort_values("persen", ascending=False)
    modal[sp] = {"abl": [{"mod": r["Modalitas"], "baik": r["Memperbaiki"], "buruk": r["Memperburuk"]} for r in rows],
                 "tabel": tabel(T, [("Modalitas", "Modalitas", "text"), ("Langkah", "Langkah", "text"), ("Memperbaiki", "Memperbaiki", "int"),
                                    ("Memperburuk", "Memperburuk", "int"), ("Kesimpulan", "Kesimpulan", "text"),
                                    ("Memperbaiki pada", "Memperbaiki pada", "text"), ("Memperburuk pada", "Memperburuk pada", "text")]),
                 "insightAbl": "Efek tiap modalitas **berbeda antar-encoder**, jadi tidak ada satu jenis data yang selalu membantu. "
                               + (f"Contohnya teks berita lengkap: membantu pada **{', '.join(bantu)}**" if bantu else "")
                               + (f", tetapi memperburuk pada **{', '.join(rusak)}**. " if rusak else ". " if bantu else "")
                               + "Cara menggabungkan data (fusion) ikut menentukan apakah sebuah modalitas berguna.",
                 "perm": [{"mod": r.modalitas, "sig": int(r.signifikan), "uji": int(r.uji), "persen": r.persen, "detail": r._4} for r in pv.itertuples()],
                 "insightPerm": f"Secara keseluruhan {int(perm.signifikan.sum())} dari {int(perm.uji.sum())} uji signifikan, tidak jauh dari {perm.uji.sum() * .05:.0f} "
                                "yang bisa muncul karena kebetulan. Jadi bobot perhatian model (halaman Bobot variabel) dibaca sebagai gambaran, bukan bukti bahwa variabel itu penting."}
simpan("model_modalitas", modal)

# ====================================================================== cara model bekerja: makro & Granger
NAMA_VAR = {"lr_DXY": "Indeks dolar AS (DXY)", "lr_VIX": "Indeks ketakutan pasar AS (VIX)", "lr_GOLD": "Harga emas", "lr_US10Y": "Imbal hasil obligasi AS 10 tahun",
            "lr_WTI_OIL": "Harga minyak WTI", "lr_USD_IDR": "Kurs rupiah per dolar", "nv_US10Y": "Volume berita obligasi AS", "nv_MARKET": "Volume berita pasar",
            "nv_USD_IDR": "Volume berita kurs", "nv_WTI_OIL": "Volume berita minyak", "sent_AGG_EMITEN": "Sentimen gabungan emiten",
            "sent_AGG_MAKRO": "Sentimen gabungan makro", "sent_MARKET_ema5": "Sentimen pasar (rata-rata 5 hari)"}
g8 = t08.copy()
g8["Nama"] = g8["Variabel X"].map(lambda v: NAMA_VAR.get(v, ("Return " + v[3:]) if v.startswith("lr_") else ("Sentimen " + v[5:]) if v.startswith("sent_") else v))
g8 = g8.sort_values("X→IHSG p(lag1..5)")
sig = g8[g8["X→IHSG p(lag1..5)"] < .05]
naik = sig[sig["jumlah koef lag1..5"] > 0].Nama.tolist(); turun = sig[sig["jumlah koef lag1..5"] < 0].Nama.tolist()
simpan("model_makro", {
    "rows": [{"nama": r.Nama, "var": r["Variabel X"], "mod": r.Modalitas, "p1": r["X→IHSG p(lag1)"], "p": r["X→IHSG p(lag1..5)"],
              "koef": r["jumlah koef lag1..5"], "pBalik": r["IHSG→X p(lag1..5)"]} for _, r in g8.iterrows()],
    "modalitas": sorted(g8.Modalitas.unique()),
    "insight": [f"**{len(sig)} variabel** signifikan membantu meramal IHSG 1 sampai 5 hari ke depan."]
               + ([f"Kenaikannya diikuti IHSG **turun**: {', '.join(turun)}."] if turun else [])
               + ([f"Kenaikannya diikuti IHSG **naik**: {', '.join(naik)}."] if naik else [])
               + (["Dolar AS yang menguat dan VIX yang naik biasanya diikuti keluarnya dana asing dari pasar berkembang seperti Indonesia."]
                  if any("DXY" in t for t in turun) and any("VIX" in t for t in turun) else [])
               + ["Uji Granger menunjukkan kemampuan membantu meramal, bukan bukti sebab-akibat langsung."],
})

# ====================================================================== cara model bekerja: rezim
t04, t26, t27, t03b = tab("T04_statistik_rezim_per_horizon"), tab("T26_kinerja_per_rezim_horizon"), tab("T27_giacomini_white_rezim"), tab("T03b_statistik_rezim_harian")
rz = {}
for H in HORIZONS:
    s = t04[t04.H == H].drop(columns="H")
    cr = s.set_index("Rezim").loc["Crisis"]
    rz[str(H)] = {"tabel": tabel(s, [("Rezim", "Rezim", "text"), ("Porsi hari (%)", "Porsi hari (%)", "num1"), ("Episode", "Episode", "int"),
                                     ("Durasi rata2 (hari)", "Durasi rata-rata (hari)", "num1"), ("Mean fwd ret (%)", "Return ke depan (%)", "num3"),
                                     ("Std fwd ret (%)", "Volatilitas (%)", "num2"), ("P(naik) (%)", "Peluang naik (%)", "num1")]),
                  "insight": f"Di horizon ini, pasar berada dalam rezim krisis sekitar **{idn(cr['Porsi hari (%)'], 0)}%** dari waktu, dengan rata-rata durasi "
                             f"{idn(cr['Durasi rata2 (hari)'], 0)} hari per episode dan volatilitas {idn(cr['Std fwd ret (%)'])}%."}
t26h = t26[t26.split == "holdout"]
perf = {m: {r: {str(int(h)): v for h, v in g_[g_.rezim == r].set_index("H")["Theil U2"].items()} for r in REZIM} for m, g_ in t26h.groupby("model")}
gw = t27[(t27.split == "holdout") & t27.model.str.startswith("TFT-")]
rez_vals = [{"d": d.strftime("%Y-%m-%d"), "c": None if pd.isna(c) else round(float(c), 1), **{f"r{H}": (None if pd.isna(v) else int(v)) for H, v in zip(HORIZONS, vs)}}
            for d, c, *vs in zip(hrg.index, hrg.close_IHSG, *[hrg[f"rezim_H{H}"] if f"rezim_H{H}" in hrg else [np.nan] * len(hrg) for H in HORIZONS])]
simpan("rezim_harian", rez_vals[::2], pub=True)
simpan("model_rezim", {"perH": rz, "perf": perf, "models": sorted(perf),
                       "harian": tabel(t03b, [("lab1", "Rezim", "text"), ("Porsi (%)", "Porsi hari (%)", "num1"), ("Mean return (%)", "Return harian (%)", "num3"),
                                              ("Std return (%)", "Volatilitas harian (%)", "num2"), ("Return terburuk (%)", "Terburuk (%)", "num2"),
                                              ("Rata-rata VIX", "Rata-rata VIX", "num1"), ("Durasi maks (hari)", "Durasi terpanjang (hari)", "int")]),
                       "insightGW": f"Uji Giacomini-White menolak \"keunggulan model sama di semua rezim\" pada **{int((gw['p GW'] < .05).sum())} dari {len(gw)}** "
                                    "kombinasi model TFT × horizon. Seberapa berguna model sangat tergantung kondisi pasar saat itu."})

# ====================================================================== cara model bekerja: bobot VSN
vsn = {}
for va in sorted(t28.varian.unique()):
    dd = t28[(t28.varian == va) & ~t28.modalitas.str.startswith("entitas:")]
    vsn[va] = {}
    for H in HORIZONS:
        m_ = dd[dd.H == H].pivot_table(index="modalitas", columns="rezim", values="bobot").reindex(columns=REZIM).sort_values("Bullish", ascending=False)
        gs = (m_["Crisis"] - m_["Bullish"]).sort_values()
        vsn[va][str(H)] = {"rows": [{"mod": k, **{r: m_.loc[k, r] for r in REZIM}} for k in m_.index],
                           "insight": f"Modalitas dengan bobot terbesar: **{m_.mean(axis=1).idxmax()}**. Saat krisis dibanding bullish, perhatian paling naik ke "
                                      f"**{gs.index[-1]}** ({gs.iloc[-1]:+.3f}) dan paling turun dari **{gs.index[0]}** ({gs.iloc[0]:+.3f})."}
    z = dd.groupby(["modalitas", "H"]).bobot.mean().unstack()
    vsn[va]["perH"] = [{"mod": k, **{str(h): z.loc[k, h] for h in z.columns}} for k in z.index]
simpan("model_bobot", {"varian": sorted(vsn), "data": vsn})

# ====================================================================== metodologi
t12 = tab("T12b_konfigurasi_20_model")
cfg = []
for _, r in t12.iterrows():
    c = json.loads(r.konfigurasi)
    cfg.append({"model": r.model, "hidden": c.get("hidden"), "dropout": c.get("dropout"), "lr": c.get("lr"), "batch": c.get("batch"),
                "layers": c.get("layers"), "heads": c.get("heads"), "L": c.get("L")})
simpan("metodologi", {"cfg": tabel(pd.DataFrame(cfg), [("model", "Model", "text"), ("hidden", "Hidden", "int"), ("dropout", "Dropout", "num3"),
                                                       ("lr", "Learning rate", "sci"), ("batch", "Batch", "int"), ("layers", "Layer", "int"),
                                                       ("heads", "Head", "int"), ("L", "Panjang input (hari)", "int")])})

print("selesai:", len(list(OUT.glob('*.json'))), "file data/,", len(list(PUB.rglob('*.json'))), "file public/data/")
