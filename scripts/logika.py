"""Logika bersama: pemuatan tabel hasil penelitian, konstanta, dan ringkasan/insight per emiten."""
from pathlib import Path
import re
import json
import numpy as np, pandas as pd

import os
DATA = Path(os.environ.get("SUMBER_DATA", Path(__file__).resolve().parent.parent / "sumber"))
TAB = DATA / "tables"
FIG = DATA / "figures"

HORIZONS = [1, 5, 22, 65, 130, 260]
H_LABEL = {1: "H+1 (harian)", 5: "H+5 (mingguan)", 22: "H+22 (bulanan)", 65: "H+65 (kuartalan)",
           130: "H+130 (semesteran)", 260: "H+260 (tahunan)"}
REZIM = ["Bullish", "Bearish", "Crisis"]
REZIM_WARNA = {"Bullish": "#2e9e5b", "Bearish": "#e0a32e", "Crisis": "#c8443a"}
SEKTOR = {"BBCA": "Perbankan", "BBRI": "Perbankan", "BMRI": "Perbankan", "BBNI": "Perbankan", "TLKM": "Telekomunikasi",
          "ASII": "Otomotif & Industri", "DSSA": "Energi", "BYAN": "Energi", "BREN": "Energi Terbarukan", "UNVR": "Konsumer",
          "ICBP": "Konsumer", "ANTM": "Pertambangan", "AMMN": "Pertambangan", "UNTR": "Alat Berat"}
EMITEN = list(SEKTOR)
NAMA = {"BBCA": "Bank Central Asia", "BBRI": "Bank Rakyat Indonesia", "BMRI": "Bank Mandiri", "BBNI": "Bank Negara Indonesia",
        "TLKM": "Telkom Indonesia", "ASII": "Astra International", "DSSA": "Dian Swastatika Sentosa", "BYAN": "Bayan Resources",
        "BREN": "Barito Renewables Energy", "UNVR": "Unilever Indonesia", "ICBP": "Indofood CBP", "ANTM": "Aneka Tambang",
        "AMMN": "Amman Mineral", "UNTR": "United Tractors"}
PENDEKATAN = ["TopDown", "TopDown-Rezim", "Individual", "Global"]
PEND_DESK = {"RW": "Random walk: harga besok = harga hari ini (pembanding naif)",
             "HM": "Rata-rata historis return (pembanding naif)",
             "TopDown": "Ramalan IHSG model terbaik × satu beta emiten",
             "TopDown-Rezim": "Ramalan IHSG × beta yang berbeda per rezim pasar",
             "Individual": "Satu model TFT terpisah khusus emiten ini",
             "Global": "Satu model TFT untuk IHSG + 14 emiten sekaligus"}
PEND_WARNA = {"RW": "#222222", "HM": "#9aa3ab", "TopDown": "#8fa3b5", "TopDown-Rezim": "#00a2e9", "Individual": "#f2b705", "Global": "#004a7c"}
FUSION_DESK = {"EF": "Early Fusion: semua variabel digabung sejak awal ke satu VSN dan satu encoder.",
               "IF": "Intermediate Fusion: tiap modalitas punya VSN dan encoder sendiri; hasilnya digabung di attention TFT.",
               "LF": "Late Fusion: satu TFT per modalitas; ramalannya digabung dengan bobot Bates-Granger.",
               "CMA": "Cross-Modal Attention: Teks menjadi query (Q); lima modalitas lain menjadi key dan value (K, V).",
               "WF": "Weighted Fusion: bobot modalitas α adaptif, dihitung attention dengan rezim pasar sebagai query."}
NAVY, KUNING = "#004a7c", "#f2b705"
DISCLAIMER = ("Dashboard ini alat bantu analisis hasil penelitian (data uji 1 Jan 2025 sampai 23 Okt 2026), "
              "**bukan rekomendasi investasi**. Keputusan jual-beli tetap ada di tangan pengguna.")












def tab(nama):
    f = TAB / f"{nama}.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def harga():
    return pd.read_parquet(DATA / "harga.parquet")


def prediksi():
    p = pd.read_parquet(DATA / "prediksi.parquet")
    p["target"] = p["target"].astype(str); p["model"] = p["model"].astype(str)
    return p


def jalur(model):
    f = DATA / "jalur_ihsg" / f"{model}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k].astype("float32") if k != "origins" else z[k] for k in z.files}


def kalender():
    return pd.to_datetime(json.load(open(DATA / "jalur_ihsg" / "kalender.json"))["dates"])


def fmt_p(p):
    if pd.isna(p):
        return "–"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def bintang(p):
    return "" if pd.isna(p) else ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "")


def idn(x, d=2):
    return "–" if pd.isna(x) else f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ------------------------------------------------------------------ ringkasan emiten
def ringkasan_emiten():
    t24, t25, t10, t09, t28, t08 = tab("T24_emiten_pendekatan_holdout"), tab("T25_emiten_mcs"), tab("T10_kointegrasi_beta_rezim"), \
        tab("T09_event_study_sentimen"), tab("T28_vsn_ef_rezim_horizon_holdout"), tab("T08_granger_hac")
    rows = []
    ent = t28[t28.modalitas.str.startswith("entitas:")].copy()
    ent["emiten"] = ent.modalitas.str.split(":").str[1]
    ent_mean = ent.groupby("emiten").bobot.mean()
    ent_rank = ent_mean.drop("IHSG", errors="ignore").rank(ascending=False)
    ent_reg = ent.groupby(["emiten", "rezim"]).bobot.mean().unstack()
    for e in EMITEN:
        d = t24[t24.emiten == e]
        if d.empty:
            continue
        u = d.groupby("pendekatan").TheilU2.mean()
        u4 = u.reindex(PENDEKATAN).dropna()
        best = u4.idxmin()
        cw = d[(d.pendekatan == best) & (d["p CW vs RW"] < 0.05)].H.tolist()
        g = d[d.pendekatan.isin(["Individual", "Global"])]
        own_better = g[(g["p DM vs TopDown"] < 0.05) & (g["DM vs TopDown"] < 0)]
        own_worse = g[(g["p DM vs TopDown"] < 0.05) & (g["DM vs TopDown"] > 0)]
        m = t25[t25.emiten == e]
        mcs_g = (m[m.pendekatan == "Global"]["MCS p"] >= 0.10).mean() * 100 if not m.empty else np.nan
        b = t10[t10.Emiten == e].iloc[0] if (t10.Emiten == e).any() else None
        ev = t09[t09.Event.str.startswith(e + " ")]
        pcols = [c for c in t09.columns if c.startswith("p[")]
        ev_sig = [] if ev.empty else [f"{r.Event.split(' ')[1]} {c[1:]}" for _, r in ev.iterrows() for c in pcols if r[c] < 0.05]
        gr = t08[t08["Variabel X"] == f"sent_{e}"]
        gr_lr = t08[t08["Variabel X"] == f"lr_{e}"]
        label = "Perlu model sendiri" if len(own_better) > 0 else "Cukup dari IHSG (TopDown)"
        rows.append({"Emiten": e, "Nama": NAMA[e], "Sektor": SEKTOR[e], "Pendekatan terbaik": best,
                     "Theil U2 terbaik": u4.min(), "U2 random walk": 1.0,
                     "Mengalahkan RW (CW, horizon)": ", ".join(f"H+{h}" for h in cw) or "–",
                     "Model sendiri signifikan lebih baik (kombinasi)": len(own_better),
                     "Model sendiri signifikan lebih buruk (kombinasi)": len(own_worse),
                     "Global dalam MCS 90% (% horizon)": mcs_g,
                     "β Bullish": b["β Bullish"] if b is not None else np.nan, "β Bearish": b["β Bearish"] if b is not None else np.nan,
                     "β Crisis": b["β Crisis"] if b is not None else np.nan, "Wald p (β sama)": b["Wald p (β sama)"] if b is not None else np.nan,
                     "R² thd IHSG": b["R² thd IHSG"] if b is not None else np.nan,
                     "Kointegrasi": b["Kointegrasi?"] if b is not None else "–",
                     "Berita: efek signifikan": "; ".join(ev_sig) or "–",
                     "Jumlah berita (pos/neg)": " / ".join(str(int(x)) for x in ev.n.tolist()) if not ev.empty else "–",
                     "Bobot berita di model IHSG": ent_mean.get(e, np.nan), "Peringkat bobot berita": ent_rank.get(e, np.nan),
                     "Bobot berita Crisis − Bullish": (ent_reg.loc[e, "Crisis"] - ent_reg.loc[e, "Bullish"]) if e in ent_reg.index else np.nan,
                     "Granger sentimen→IHSG p": gr["X→IHSG p(lag1..5)"].iloc[0] if not gr.empty else np.nan,
                     "Granger return→IHSG p": gr_lr["X→IHSG p(lag1..5)"].iloc[0] if not gr_lr.empty else np.nan,
                     "Rekomendasi pemodelan": label})
    return pd.DataFrame(rows)


def kalimat_insight(r):
    """Kalimat insight otomatis untuk satu emiten (hanya klaim yang didukung uji 5%)."""
    s = []
    u = r["Theil U2 terbaik"]
    s.append(f"**Pendekatan paling akurat: {r['Pendekatan terbaik']}** (Theil U2 rata-rata {idn(u, 4)}; "
             + ("lebih akurat daripada random walk)." if u < 1 else "rata-rata **belum** mengalahkan random walk).") )
    if r["Mengalahkan RW (CW, horizon)"] != "–":
        s.append(f"Signifikan mengalahkan random walk (Clark-West 5%) pada {r['Mengalahkan RW (CW, horizon)']}.")
    else:
        s.append("Belum ada horizon yang signifikan mengalahkan random walk (Clark-West 5%).")
    if r["Model sendiri signifikan lebih baik (kombinasi)"] > 0:
        s.append(f"Model khusus (Individual/Global) **signifikan lebih akurat** daripada TopDown pada "
                 f"{r['Model sendiri signifikan lebih baik (kombinasi)']} kombinasi pendekatan × horizon → emiten ini **perlu model sendiri**.")
    else:
        s.append("Model khusus tidak pernah signifikan lebih akurat daripada TopDown → ramalan **cukup diturunkan dari IHSG**.")
    if r["Model sendiri signifikan lebih buruk (kombinasi)"] > 0:
        s.append(f"Catatan: pada {r['Model sendiri signifikan lebih buruk (kombinasi)']} kombinasi lain model khusus justru signifikan lebih buruk daripada TopDown.")
    if not pd.isna(r["Wald p (β sama)"]):
        arah = "berubah antarrezim" if r["Wald p (β sama)"] < 0.05 else "relatif sama antarrezim"
        s.append(f"Sensitivitas terhadap IHSG (β) {arah} (Wald p {fmt_p(r['Wald p (β sama)'])}): "
                 f"Bullish {idn(r['β Bullish'])}, Bearish {idn(r['β Bearish'])}, Crisis {idn(r['β Crisis'])}.")
    if r["Berita: efek signifikan"] != "–":
        s.append(f"Berita emiten ini berdampak signifikan pada return di sekitar hari berita ({r['Berita: efek signifikan']}).")
    if not pd.isna(r["Bobot berita Crisis − Bullish"]):
        arah = "naik" if r["Bobot berita Crisis − Bullish"] > 0 else "turun"
        s.append(f"Di model IHSG, bobot berita emiten ini **{arah} saat Crisis** dibanding Bullish "
                 f"(peringkat {int(r['Peringkat bobot berita'])} dari 14; deskriptif, bukan uji).")
    if not pd.isna(r["Granger sentimen→IHSG p"]) and r["Granger sentimen→IHSG p"] < 0.05:
        s.append(f"Sentimen berita emiten ini signifikan Granger-cause IHSG (p {fmt_p(r['Granger sentimen→IHSG p'])}).")
    return s






def hs(lst):
    lst = sorted(set(int(h) for h in lst))
    return ", ".join(f"H+{h}" for h in lst)


def rincian_emiten(e):
    """Pernyataan terstruktur per emiten: lebih baik, lebih buruk, dampak, berita, dan tabel faktor (semua dari uji 5%)."""
    t24, t25, t10, t09, t08, t28 = tab("T24_emiten_pendekatan_holdout"), tab("T25_emiten_mcs"), tab("T10_kointegrasi_beta_rezim"), \
        tab("T09_event_study_sentimen"), tab("T08_granger_hac"), tab("T28_vsn_ef_rezim_horizon_holdout")
    d = t24[t24.emiten == e]; m = t25[t25.emiten == e]
    baik, buruk, dampak, berita, faktor = [], [], [], [], []
    for a in PENDEKATAN:
        x = d[d.pendekatan == a]
        cw = x[x["p CW vs RW"] < .05].H
        if len(cw):
            baik.append(f"**{a}** signifikan lebih akurat daripada random walk pada {hs(cw)} (Clark-West).")
        if a in ("Individual", "Global"):
            bt = x[(x["p DM vs TopDown"] < .05) & (x["DM vs TopDown"] < 0)].H
            wr = x[(x["p DM vs TopDown"] < .05) & (x["DM vs TopDown"] > 0)].H
            if len(bt):
                baik.append(f"**{a}** signifikan lebih akurat daripada TopDown pada {hs(bt)} (DM).")
            if len(wr):
                buruk.append(f"**{a}** signifikan lebih buruk daripada TopDown pada {hs(wr)} (DM).")
        mm = m[m.pendekatan == a]
        out = mm[mm["MCS p"] < .10].H
        if len(out) and len(out) >= 3:
            buruk.append(f"**{a}** tersingkir dari himpunan model terbaik (MCS 90%) pada {hs(out)}.")
    rw_best = []
    for H, g in d.groupby("H"):
        if g.TheilU2.min() >= 1 and (g.pendekatan == "RW").any():
            rw_best.append(H)
    if rw_best:
        buruk.append(f"Tidak ada pendekatan yang mengalahkan random walk (Theil U2 ≥ 1) pada {hs(rw_best)}.")
    mz = d[(d.pendekatan.isin(PENDEKATAN)) & (d["MZ p(b=0)"] < .05)]
    # dampak & sensitivitas
    b = t10[t10.Emiten == e]
    if not b.empty:
        b = b.iloc[0]
        bc, bb = b["β Crisis"], b["β Bullish"]
        sig = b["Wald p (β sama)"] < .05
        dampak.append(f"β terhadap IHSG: Bullish {idn(bb)}, Bearish {idn(b['β Bearish'])}, Crisis {idn(bc)} — "
                      + (f"**berubah signifikan antarrezim** (Wald p {fmt_p(b['Wald p (β sama)'])})" if sig else "tidak berbeda signifikan antarrezim") + ".")
        if sig:
            bs = {r: b[f"β {r}"] for r in REZIM}
            hi, lo = max(bs, key=bs.get), min(bs, key=bs.get)
            dampak.append(f"Emiten ini **paling peka** terhadap gerak IHSG saat **{hi}** (β {idn(bs[hi])}) dan **paling tahan** saat **{lo}** (β {idn(bs[lo])}).")
        faktor.append({"Faktor": "IHSG (β per rezim)", "Uji": "Wald kesamaan β", "p": b["Wald p (β sama)"],
                       "Signifikan?": "Ya" if sig else "Tidak", "Arah / dampak": f"β Bullish {idn(bb)} · Bearish {idn(b['β Bearish'])} · Crisis {idn(bc)}",
                       "Berlaku untuk": e})
        ko = str(b["Kointegrasi?"]).lower().startswith("y")
        faktor.append({"Faktor": "Harga jangka panjang", "Uji": "Kointegrasi Engle-Granger", "p": b["EG p"], "Signifikan?": "Ya" if ko else "Tidak",
                       "Arah / dampak": "harga bergerak searah IHSG jangka panjang" if ko else "tidak terkunci dengan IHSG", "Berlaku untuk": f"{e} ↔ IHSG"})
    for var, nama in [(f"lr_{e}", f"Return {e}"), (f"sent_{e}", f"Sentimen berita {e}")]:
        g = t08[t08["Variabel X"] == var]
        if g.empty:
            continue
        g = g.iloc[0]; p1, p2 = g["X→IHSG p(lag1..5)"], g["IHSG→X p(lag1..5)"]
        arah = ""
        if "koef lag1" in g and not pd.isna(g.get("koef lag1")):
            arah = " (arah positif)" if g["koef lag1"] > 0 else " (arah negatif)"
        if p1 < .05:
            dampak.append(f"**{nama} signifikan membantu meramal IHSG** (Granger p {fmt_p(p1)}){arah}.")
        if p2 < .05:
            dampak.append(f"IHSG signifikan membantu meramal {nama.lower()} (Granger p {fmt_p(p2)}).")
        faktor.append({"Faktor": nama, "Uji": "Granger X→IHSG (lag 1..5)", "p": p1, "Signifikan?": "Ya" if p1 < .05 else "Tidak",
                       "Arah / dampak": ("memengaruhi IHSG" + arah) if p1 < .05 else "tidak terbukti memengaruhi IHSG", "Berlaku untuk": "IHSG"})
        if pd.isna(p2):
            continue
        faktor.append({"Faktor": nama, "Uji": "Granger IHSG→X (lag 1..5)", "p": p2, "Signifikan?": "Ya" if p2 < .05 else "Tidak",
                       "Arah / dampak": "dipengaruhi IHSG" if p2 < .05 else "tidak terbukti dipengaruhi IHSG", "Berlaku untuk": e})
    if not [x for x in dampak if "IHSG" in x and "Granger" in x]:
        dampak.append("Return dan sentimen emiten ini tidak terbukti memengaruhi IHSG keesokan harinya (Granger 5%).")
    ent = t28[t28.modalitas.str.startswith("entitas:")].copy()
    if not ent.empty:
        ent["em"] = ent.modalitas.str.split(":").str[1]
        mean = ent.groupby("em").bobot.mean().drop("IHSG", errors="ignore"); rk = mean.rank(ascending=False)
        rg = ent[ent.em == e].groupby("rezim").bobot.mean()
        if e in rk.index and {"Crisis", "Bullish"} <= set(rg.index):
            dampak.append(f"Di model IHSG, berita {e} berbobot peringkat **{int(rk[e])} dari {len(rk)}**; saat Crisis bobotnya "
                          + ("**naik**" if rg["Crisis"] > rg["Bullish"] else "**turun**") + f" ({idn(rg['Bullish'], 3)} → {idn(rg['Crisis'], 3)}; deskriptif).")
    # berita
    ev = t09[t09.Event.str.startswith(e + " ")]
    for _, r in ev.iterrows():
        jenis = r.Event.split(" ")[1]
        for w, lab in zip(["[0,0]", "[1,1]", "[1,5]", "[1,22]"], ["pada hari berita", "sehari setelahnya", "5 hari setelahnya", "22 hari setelahnya"]):
            p, car = r[f"p{w}"], r[f"CAR{w} (%)"]
            if p < .05:
                berita.append(f"Berita **{jenis}** diikuti return abnormal **{car:+.2f}%** {lab} (p {fmt_p(p)}, n = {int(r.n)}) → "
                              + ("**menaikkan**" if car > 0 else "**menurunkan**") + f" harga {e}.")
            faktor.append({"Faktor": f"Berita {jenis} {e}", "Uji": f"Event study CAR{w}", "p": p, "Signifikan?": "Ya" if p < .05 else "Tidak",
                           "Arah / dampak": f"CAR {car:+.2f}% (" + ("naik" if car > 0 else "turun") + ")", "Berlaku untuk": e})
    if ev.empty:
        berita.append("Tidak ada cukup berita ekstrem untuk diuji.")
    elif not berita:
        berita.append(f"Berita sangat positif/negatif tentang {e} **tidak** diikuti return abnormal yang signifikan (n pos/neg = "
                      + " / ".join(str(int(x)) for x in ev.n) + ").")
    return baik, buruk, dampak, berita, pd.DataFrame(faktor)


def signifikansi_modalitas(split="holdout"):
    """Per modalitas: kapan signifikan memperbaiki / memperburuk (ablasi, DM kumulatif), permutation importance, Granger."""
    t18, t33, t08 = tab("T18_signifikansi_ablasi"), tab("T33_permutation_importance"), tab("T08_granger_hac")
    langkah = {"Makro": ("S1_Baseline", "S2_Fundamental", "menambah makro ke model harga"),
               "Sentimen": ("S2_Fundamental", "S3a_Fund+Sent", "menambah sentimen ke harga+makro"),
               "Teknikal": ("S2_Fundamental", "S3b_Fund+Tek", "menambah teknikal ke harga+makro"),
               "Teks": ("S2_Fundamental", "S3c_Fund+Teks", "menambah embedding teks ke harga+makro"),
               "Rezim": ("S3_Multimodal", "S4_Full+Rezim", "menambah rezim ke model multimodal"),
               "Teks (ke model lengkap)": ("S4_Full+Rezim", "S5_Full+Teks", "menambah teks ke model lengkap + rezim")}
    rows = []
    x = t18[t18.split == split]
    for mod, (a, b, desk) in langkah.items():
        z = x[(x.dari == a) & (x.ke == b)]
        for v, g in z.groupby("varian"):
            bt = g[(g["p DM kumulatif"] < .05) & (g["ΔRMSE kumulatif (%)"] < 0)]
            wr = g[(g["p DM kumulatif"] < .05) & (g["ΔRMSE kumulatif (%)"] > 0)]
            rows.append({"modalitas": mod, "langkah": desk, "varian": v, "memperbaiki": hs(bt.H), "memperburuk": hs(wr.H),
                         "n_baik": len(bt), "n_buruk": len(wr), "ΔRMSE median (%)": g["ΔRMSE kumulatif (%)"].median()})
    abl = pd.DataFrame(rows)
    p = t33.copy()
    p["sig"] = p["p DM (permuted lebih buruk)"] < .05
    perm = p.groupby("modalitas").agg(uji=("sig", "size"), signifikan=("sig", "sum")).reset_index()
    perm_det = p[p.sig].groupby("modalitas").apply(lambda g: "; ".join(f"{m} {hs(gg.H)}" for m, gg in g.groupby("model")), include_groups=False)
    perm["model & horizon signifikan"] = perm.modalitas.map(perm_det).fillna("–")
    gr = t08[t08["X→IHSG p(lag1..5)"] < .05][["Variabel X", "Modalitas", "X→IHSG p(lag1..5)"]]
    return abl, perm, gr
