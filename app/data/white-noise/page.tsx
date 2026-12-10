import type { Metadata } from "next";
import D from "@/data/white_noise.json";
import { Header, Stats, Section, Insight, DataTable, Disclaimer } from "@/components/ui";
import { fmtP } from "@/lib/format";
import VRChart from "./VRChart";

export const metadata: Metadata = { title: "Uji white noise" };

const KOL: [keyof (typeof D.rows)[number], string][] = [["lb10", "LB10"], ["lb2", "LB² 22"], ["arch", "ARCH-LM"], ["bds", "BDS"], ["runs", "Runs"], ["jb", "JB"]];

export default function Page() {
  return (
    <>
      <Header eyebrow="Karakter data · 2015 – 2026" title="Uji white noise"
        sub="Sebelum meramal, perlu dicek dulu: apakah return IHSG dan emiten benar-benar acak (white noise), atau masih ada pola yang bisa dipelajari model." />
      <Stats items={D.stat} />
      <Section title="Hasil uji per variabel"
        baca="Angka adalah p-value. Hijau berarti signifikan (p di bawah 0,05): ada autokorelasi (LB10), volatilitas berkelompok (LB² dan ARCH-LM), pola nonlinear (BDS), urutan naik-turun tidak acak (Runs), atau distribusi tidak normal (JB). White noise ditentukan dari Ljung-Box lag 10.">
        <div className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="border-b border-line text-subtle">
                <th className="py-2 pr-5 text-left font-medium">Variabel</th>
                {KOL.map(([, l]) => <th key={l} className="num whitespace-nowrap py-2 pr-5 text-right font-medium">{l}</th>)}
                <th className="py-2 pr-5 text-left font-medium">White noise?</th>
                <th className="py-2 pr-5 text-left font-medium">Pola (variance ratio)</th>
              </tr>
            </thead>
            <tbody>
              {D.rows.map((r) => (
                <tr key={r.v} className="border-b border-line/60">
                  <td className={`num py-2.5 pr-5 ${r.v === "IHSG" ? "font-semibold text-text" : "text-text"}`}>{r.v}</td>
                  {KOL.map(([k]) => {
                    const p = r[k] as number;
                    return <td key={k} className={`num pr-5 text-right ${p < 0.05 ? "text-accent" : "text-muted"}`}>{fmtP(p)}</td>;
                  })}
                  <td className={`pr-5 ${r.wn ? "text-text" : "text-subtle"}`}>{r.wn ? "Ya" : "Tidak"}</td>
                  <td className="pr-5">
                    <span className={r.pola === "Momentum" ? "text-amber" : r.pola === "Mean reversion" ? "text-blue" : "text-subtle"}>{r.pola}</span>
                    {r.q && <span className="num ml-2 text-[11.5px] text-subtle">{r.q}</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Insight items={D.insight} />
      </Section>
      <Section title="Variance ratio: berbalik arah atau melanjutkan arah?"
        baca="Rasio varians return q hari dibanding q kali varians harian. Di atas 1 berarti return cenderung melanjutkan arah (momentum), di bawah 1 cenderung berbalik (mean reversion). Titik terang berarti signifikan 5%.">
        <VRChart vr={D.vr} />
      </Section>
      <Section title="Uji akar unit (stasioneritas)"
        baca="ADF dan PP: p di bawah 0,05 berarti stasioner. KPSS kebalikannya: p di atas 0,05 berarti stasioner. Model hanya bisa dilatih dengan baik pada data yang stasioner.">
        <DataTable t={D.unitRoot} dense />
      </Section>
      <Disclaimer />
    </>
  );
}
