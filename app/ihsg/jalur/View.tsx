"use client";
import { useEffect, useMemo, useState } from "react";
import D from "@/data/ihsg_jalur.json";
import { Pick } from "@/components/controls";
import { Section, Note, Legend, DataTable } from "@/components/ui";
import { Garis } from "@/components/charts";
import { HORIZONS, H_LABEL, idn } from "@/lib/format";

type Harian = { start: number; dates: string[]; close: (number | null)[]; lr: (number | null)[] };
type J = { origins: number[]; P: number[][]; Q10: number[][]; Q90: number[][] };

export default function View() {
  const [m, setM] = useState(D.models[0].m);
  const [hr, setHr] = useState<Harian | null>(null);
  const [j, setJ] = useState<J | null>(null);
  const [i, setI] = useState(0);
  useEffect(() => { fetch("/data/ihsg_harian.json").then((r) => r.json()).then(setHr); }, []);
  useEffect(() => { setJ(null); fetch(`/data/jalur/${m}.json`).then((r) => r.json()).then(setJ); }, [m]);
  const calc = useMemo(() => {
    if (!hr || !j) return null;
    const ii = Math.min(i, j.origins.length - 1);
    const o = j.origins[ii] - hr.start;
    const p0 = hr.close[o]!;
    const n = Math.min(j.P[ii].length, hr.dates.length - o - 1);
    let cum = 0;
    const path: Record<string, unknown>[] = [];
    for (let k = Math.max(0, o - 180); k <= o; k++) path.push({ d: hr.dates[k], lalu: hr.close[k] });
    const steps: Record<string, unknown>[] = [];
    let inBand = 0, cnt = 0, sm = 0, sa = 0, mm = 0, ma = 0;
    const pr: number[] = [], ac: number[] = [];
    for (let k = 0; k < n; k++) {
      cum += j.P[ii][k] / 1e5;
      path.push({ d: hr.dates[o + 1 + k], aktual: hr.close[o + 1 + k], ramal: p0 * Math.exp(cum) });
      const a = hr.lr[o + 1 + k];
      steps.push({ s: k + 1, lo: j.Q10[ii][k] / 1e3, hi: j.Q90[ii][k] / 1e3, med: j.P[ii][k] / 1e3, akt: a == null ? null : a / 1e3 });
      if (a != null) { cnt++; if (a >= j.Q10[ii][k] && a <= j.Q90[ii][k]) inBand++; ac.push(a); pr.push(j.P[ii][k]); }
    }
    const sd = (x: number[]) => { const mu = x.reduce((s, v) => s + v, 0) / x.length; return Math.sqrt(x.reduce((s, v) => s + (v - mu) ** 2, 0) / x.length); };
    void sm; void sa; void mm; void ma;
    const tabel = HORIZONS.filter((h) => h <= n).map((h) => {
      const r = path.find((x) => x.d === hr.dates[o + h]) as { aktual: number | null; ramal: number; d: string };
      return [H_LABEL[h], r.d, r.ramal, r.aktual, (r.ramal / p0 - 1) * 100, r.aktual == null ? null : (r.aktual / p0 - 1) * 100];
    });
    return { path, steps, o: hr.dates[o], tabel, rasio: cnt ? sd(pr) / sd(ac) : 0, cak: cnt ? (inBand / cnt) * 100 : 0, nOrig: j.origins.length };
  }, [hr, j, i]);
  return (
    <>
      <div className="mb-8 flex flex-wrap items-end gap-6">
        <Pick label="Model" value={m} onChange={setM} options={D.models.map((x) => ({ v: x.m, l: `${x.m} · U2 ${idn(x.u2, 4)}` }))} />
        {calc && j && (
          <label className="flex min-w-[280px] flex-1 flex-col gap-1.5">
            <span className="text-[12px] text-subtle">Tanggal asal ramalan: <span className="num text-text">{calc.o}</span></span>
            <input type="range" min={0} max={j.origins.length - 1} value={Math.min(i, j.origins.length - 1)} onChange={(e) => setI(+e.target.value)} className="accent-[#34d399]" />
          </label>
        )}
      </div>
      {!calc ? <div className="flex h-[420px] items-center justify-center text-[13px] text-subtle">Memuat data...</div> : (
        <>
          <Section title="Jalur yang diramal dan yang terjadi" baca="Garis abu-abu: IHSG sebelum tanggal asal. Garis putih: yang benar-benar terjadi. Garis hijau: jalur yang diramal model pada tanggal asal. Tanggal asal digeser per minggu.">
            <Legend items={[{ label: "Sebelum tanggal asal", color: "#52525b" }, { label: "Aktual", color: "#fafafa" }, { label: `Ramalan ${m}`, color: "#34d399" }]} />
            <Garis data={calc.path} x="d" h={400} series={[{ key: "lalu", label: "Sebelum", color: "#52525b" }, { key: "aktual", label: "Aktual", color: "#fafafa", width: 1.8 }, { key: "ramal", label: "Ramalan", color: "#34d399", width: 2.2 }]} />
            <div className="mt-6">
              <DataTable dense t={{ cols: [{ key: "h", label: "Horizon", fmt: "text" }, { key: "d", label: "Tanggal", fmt: "text" }, { key: "r", label: "Ramalan", fmt: "int" },
                { key: "a", label: "Aktual", fmt: "int" }, { key: "pr", label: "Perubahan diramal (%)", fmt: "num2" }, { key: "pa", label: "Perubahan aktual (%)", fmt: "num2" }], rows: calc.tabel }} />
            </div>
          </Section>
          <Section title="Ketidakpastian per hari" baca="Titik putih: return harian aktual. Garis hijau: median ramalan. Area: rentang P10 sampai P90 per hari. Satuan dalam persen.">
            <Garis data={calc.steps} x="s" h={300} yFmt={(v) => `${idn(v, 1)}%`} band={{ lo: "lo", hi: "hi", color: "#34d399" }}
              series={[{ key: "med", label: "Median", color: "#34d399" }, { key: "akt", label: "Aktual", color: "#d4d4d8", width: 0.8 }]} />
            <Note t={`Variasi ramalan median per hari hanya sekitar **${idn(calc.rasio * 100, 0)}%** dari variasi return aktual, dan rentang P10 sampai P90 memuat **${idn(calc.cak, 0)}%** return aktual dari tanggal asal ini. Model tidak mencoba menebak naik-turun harian yang acak; nilai tambahnya ada pada kecenderungan jangka menengah-panjang dan pada rentang ketidakpastian.`} />
          </Section>
        </>
      )}
    </>
  );
}
