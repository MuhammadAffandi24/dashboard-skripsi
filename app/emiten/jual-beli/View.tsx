"use client";
import { useEffect, useState } from "react";
import D from "@/data/jual_beli.json";
import M from "@/data/meta.json";
import { Seg, Pick, SPLIT_OPT } from "@/components/controls";
import { Section, Stats, Insight, Note, Legend, DataTable, type Tabel } from "@/components/ui";
import { Garis } from "@/components/charts";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { useEmiten, EMITEN } from "@/lib/useEmiten";
import { HORIZONS, idn, fmtP, bintang } from "@/lib/format";
import { divergen } from "@/lib/warna";

type G = { ret: number; sharpe: number; mdd: number; p: number; tx: number; eks: number };
type Per = { best: string | null; bh: { ret: number; sharpe: number; mdd: number }; grid: Record<string, Record<string, G>> };
type S = { stat: { label: string; nilai: string; ket: string }[]; ringkas: Tabel; per: Record<string, Per>; insight: string[] };
type K = Record<string, { dates: string[]; seri: Record<string, (number | null)[]> }>;
const PEND = ["TopDown", "TopDown-Rezim", "Individual", "Global"];

export default function View() {
  const [split, setSplit] = useState<"holdout" | "val">("holdout");
  const [e, setE] = useEmiten();
  const [H, setH] = useState(22);
  const [k, setK] = useState<K | null>(null);
  useEffect(() => { fetch("/data/kurva_emiten.json").then((r) => r.json()).then(setK); }, []);
  const s = (D as unknown as Record<string, S>)[split];
  const per = s.per[e];
  const best = per?.best ?? "Global";
  const g = per?.grid[best]?.[String(H)];
  const kv = k?.[e];
  const data = split === "holdout" && kv
    ? kv.dates.map((d, i) => ({ d, bh: kv.seri["Beli lalu tahan"]?.[i], st: kv.seri[`Sinyal H+${H}`]?.[i] }))
    : [];
  const cells: Cell[][] = per ? PEND.map((a) => HORIZONS.map((h) => {
    const x = per.grid[a]?.[String(h)];
    if (!x) return { bg: "#18181b" };
    const d = x.sharpe - per.bh.sharpe;
    return { text: `${x.ret > 0 ? "+" : ""}${idn(x.ret, 1)}%${bintang(x.p)}`, bg: divergen(Math.max(-1, Math.min(1, d / 1.2))), strong: x.p < 0.05,
      title: `Sharpe ${idn(x.sharpe, 3)} (beli lalu tahan ${idn(per.bh.sharpe, 3)}), p JKM ${fmtP(x.p)}` };
  })) : [];
  return (
    <>
      <div className="mb-6 max-w-[820px] text-[14px] leading-relaxed text-muted">
        Aturannya: <b>beli saham</b> ketika ramalan return emiten untuk H hari ke depan positif, <b>jual dan pegang kas</b> ketika negatif. Tidak ada
        short selling. Setiap pembelian dipotong biaya 0,15% dan setiap penjualan 0,25% (termasuk pajak jual). Pembandingnya adalah membeli saham yang sama
        di awal lalu menahannya sampai akhir. Dividen belum dihitung.
        <span className="mt-3 block">
          Keempat pendekatan memakai TFT. Model dasarnya <b>TFT-BiLSTM-EF</b>, dipilih dari validasi 2020–2024 supaya data uji 2025–2026 tetap murni
          untuk menilai. Bedanya hanya cara menurunkan ramalan ke emiten: TopDown dan TopDown-Rezim memetakan ramalan IHSG dengan beta emiten,
          Individual melatih satu TFT per emiten, dan Global melatih satu TFT untuk IHSG dan 14 emiten sekaligus.
        </span>
      </div>
      <div className="mb-8"><Seg label="Data" value={split} onChange={setSplit} options={SPLIT_OPT} /></div>
      <Stats items={s.stat} />
      <Insight items={s.insight} />

      <Section title={`${e}: nilai investasi Rp1 dari awal periode`}
        baca={`Strategi memakai ramalan pendekatan ${best} (pendekatan paling akurat untuk ${e}) dengan sinyal H+${H}. Garis putih: beli lalu tahan.`}>
        <div className="mb-6 flex flex-wrap items-end gap-6">
          <Pick label="Emiten" value={e} onChange={setE} options={EMITEN.map((x) => ({ v: x, l: `${x} · ${(M.nama as Record<string, string>)[x]}` }))} />
          <Seg label="Sinyal" value={H} onChange={setH} options={HORIZONS.map((h) => ({ v: h, l: `H+${h}` }))} />
        </div>
        {split === "holdout" ? (
          !kv ? <div className="flex h-[340px] items-center justify-center text-[13px] text-subtle">Memuat data...</div> : (
            <>
              <Legend items={[{ label: "Beli lalu tahan", color: "#fafafa" }, { label: `Jual beli dengan sinyal ${best} H+${H}`, color: "#34d399" }]} />
              <Garis data={data} x="d" h={340} ref1={1} yFmt={(v) => `Rp${idn(v, 2)}`} xFmt={(v: string) => v.slice(0, 7)}
                series={[{ key: "bh", label: "Beli lalu tahan", color: "#fafafa", width: 1.6 }, { key: "st", label: "Strategi", color: "#34d399", width: 1.8 }]} />
            </>
          )
        ) : <p className="text-[13.5px] text-subtle">Kurva hanya tersedia untuk data uji. Angka validasi ada di tabel di bawah.</p>}
        {g && per && (
          <div className="mt-6 grid grid-cols-2 gap-x-8 sm:grid-cols-4">
            {[
              ["Return strategi", `${idn(g.ret, 2)}%`, `beli lalu tahan ${idn(per.bh.ret, 2)}%`],
              ["Sharpe", idn(g.sharpe, 3), `beli lalu tahan ${idn(per.bh.sharpe, 3)}`],
              ["Turun terdalam", `${idn(g.mdd, 2)}%`, `beli lalu tahan ${idn(per.bh.mdd, 2)}%`],
              ["p JKM", fmtP(g.p), `${g.tx} transaksi, ${idn(g.eks, 0)}% waktu memegang saham`],
            ].map(([l, v, k2]) => (
              <div key={l} className="border-b border-line/60 py-3">
                <div className="text-[12.5px] text-muted">{l}</div>
                <div className="num mt-1 text-[20px] text-accent">{v}</div>
                <div className="text-[12px] text-subtle">{k2}</div>
              </div>
            ))}
          </div>
        )}
        {g && per && (
          <Note warn={g.p >= 0.05} t={g.p < 0.05
            ? `Untuk ${e} dengan sinyal H+${H}, Sharpe strategi **signifikan ${g.sharpe > per.bh.sharpe ? "lebih tinggi" : "lebih rendah"}** daripada beli lalu tahan (p ${fmtP(g.p)}).`
            : `Untuk ${e} dengan sinyal H+${H}, selisih Sharpe dengan beli lalu tahan **tidak signifikan** (p ${fmtP(g.p)}), jadi perbedaan return di grafik belum bisa dianggap keunggulan nyata.`} />
        )}
      </Section>

      <Section title={`${e}: semua pendekatan dan sinyal`}
        baca="Angka adalah return kumulatif setelah biaya. Hijau berarti Sharpe lebih tinggi daripada beli lalu tahan, merah lebih rendah. Bintang berarti signifikan (uji Jobson-Korkie-Memmel). Arahkan kursor ke sel untuk melihat Sharpe dan p-value.">
        {per && <Heatmap rows={PEND} cols={HORIZONS.map((h) => `H+${h}`)} cells={cells} rowW={120} minCol={84} />}
        {per && <p className="mt-3 text-[12.5px] text-subtle">Beli lalu tahan {e}: return {idn(per.bh.ret, 2)}%, Sharpe {idn(per.bh.sharpe, 3)}.</p>}
      </Section>

      <Section title="Ringkasan 14 emiten"
        baca="Satu baris per emiten: pendekatan paling akurat, dengan sinyal yang Sharpe-nya tertinggi. Karena sinyal dipilih setelah melihat hasil, tabel ini menunjukkan batas atas, bukan hasil yang bisa diharapkan.">
        <DataTable t={s.ringkas} dense />
      </Section>
    </>
  );
}
