"use client";
import D from "@/data/emiten_akurasi.json";
import M from "@/data/meta.json";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { Section, Note, DataTable, Legend, type Tabel } from "@/components/ui";
import { Pick } from "@/components/controls";
import { Garis, Batang } from "@/components/charts";
import { useEmiten, EMITEN } from "@/lib/useEmiten";
import { HORIZONS, PEND_WARNA, idn } from "@/lib/format";

const P4 = ["TopDown", "TopDown-Rezim", "Individual", "Global"];
const DESK = M.pendDesk as Record<string, string>;
const COLS = HORIZONS.map((h) => `H+${h}`);

export default function View() {
  const [e, setE] = useEmiten();
  const gb = D.gridBest as Record<string, Record<string, { p: string; u2: number }>>;
  const best: Cell[][] = EMITEN.map((em) => HORIZONS.map((h) => {
    const x = gb[em]?.[String(h)];
    return x ? { text: `${x.p === "TopDown-Rezim" ? "TD-Rezim" : x.p} ${idn(x.u2, 3)}`, bg: PEND_WARNA[x.p] + (x.u2 < 1 ? "cc" : "55"), strong: x.u2 < 1 } : { bg: "#18181b" };
  }));
  const vs = D.vsTD as Record<string, Record<string, Record<string, number>>>;
  const vsCells = (a: string): Cell[][] => EMITEN.map((em) => HORIZONS.map((h) => {
    const s = vs[a]?.[em]?.[String(h)] ?? 0;
    return { text: s === 1 ? "lebih baik" : s === -1 ? "lebih buruk" : "", bg: s === 1 ? "#34d39999" : s === -1 ? "#f8717199" : "#18181b" };
  }));
  const det = (D.detail as Record<string, { lines: Record<string, Record<string, number>>; tabel: Tabel }>)[e];
  const lineData = HORIZONS.map((h) => ({ h: `H+${h}`, ...Object.fromEntries(Object.entries(det.lines).map(([m, v]) => [m, v[String(h)]])) }));
  return (
    <>
      <dl className="mb-10 grid gap-x-10 gap-y-3 md:grid-cols-2">
        {P4.map((k) => (
          <div key={k} className="flex gap-3 text-[13.5px]">
            <span className="mt-[7px] h-2 w-2 shrink-0 rounded-full" style={{ background: PEND_WARNA[k] }} />
            <div><dt className="font-medium">{k}</dt><dd className="text-muted">{DESK[k]}</dd></div>
          </div>
        ))}
      </dl>
      <Section title="Pendekatan terbaik per emiten dan horizon"
        baca="Warna menunjukkan pendekatan dengan error terkecil, angka adalah Theil U2-nya. Sel terang berarti lebih akurat daripada random walk (U2 di bawah 1); sel redup berarti belum.">
        <Heatmap rows={EMITEN} cols={COLS} cells={best} minCol={104} rowW={64} />
        <Note t={D.insightGrid} />
      </Section>
      <Section title="Model khusus dibanding TopDown"
        baca="Hijau: model khusus (Global atau Individual) signifikan lebih akurat daripada TopDown. Merah: signifikan lebih buruk. Kosong: tidak berbeda signifikan (Diebold-Mariano 5%).">
        <div className="grid gap-10 lg:grid-cols-2">
          {["Global", "Individual"].map((a) => (
            <div key={a}>
              <div className="mb-3 text-[13px] font-medium">{a} dibanding TopDown</div>
              <Heatmap rows={EMITEN} cols={COLS} cells={vsCells(a)} small rowW={56} minCol={52} />
            </div>
          ))}
        </div>
        <Note t={D.insightTD} />
      </Section>
      <Section title="Seberapa sering tiap pendekatan termasuk yang terbaik"
        baca="Model Confidence Set (MCS) 90% adalah himpunan pendekatan yang tidak bisa disingkirkan sebagai yang terbaik. Makin sering masuk, makin bisa diandalkan.">
        <Batang data={D.mcs} x="p" horizontal h={260} labels yFmt={(v) => `${idn(v, 0)}%`} series={[{ key: "v", label: "% kombinasi di dalam MCS", color: "#60a5fa" }]} />
        <Note t={D.insightMCS} warn />
      </Section>
      <Section title={`Rincian ${e}`} baca="Theil U2 tiap pendekatan di tiap horizon. Garis putus-putus adalah pembanding naif.">
        <div className="mb-5"><Pick label="Emiten" value={e} onChange={setE} options={EMITEN.map((k) => ({ v: k, l: k }))} /></div>
        <Legend items={Object.keys(det.lines).map((m) => ({ label: m, color: PEND_WARNA[m], dash: m === "RW" || m === "HM" }))} />
        <Garis data={lineData} x="h" h={320} yFmt={(v) => idn(v, 3)} ref1={1}
          series={Object.keys(det.lines).map((m) => ({ key: m, label: m, color: PEND_WARNA[m], dash: m === "RW" || m === "HM", dot: true, width: P4.includes(m) ? 2 : 1.2 }))} />
        <div className="mt-6"><DataTable t={det.tabel} dense /></div>
      </Section>
    </>
  );
}
