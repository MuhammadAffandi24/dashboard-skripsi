import Link from "next/link";
import D from "@/data/ringkasan.json";
import PB from "@/data/ihsg_perbandingan.json";
import UJ from "@/data/ihsg_uji.json";
import FU from "@/data/model_fusion.json";
import PETA from "@/data/emiten_peta.json";
import SEN from "@/data/emiten_sensitivitas.json";
import WN from "@/data/white_noise.json";
import MK from "@/data/model_makro.json";
import JB from "@/data/jual_beli.json";
import KT from "@/data/emiten_keterkaitan.json";
import { Md, Disclaimer } from "@/components/ui";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { divergen } from "@/lib/warna";
import { idn, fmtP, HORIZONS, H_LABEL } from "@/lib/format";
import U2Chart from "./_v/U2Chart";
import HeroChart from "./_v/HeroChart";
import BetaChart from "./_v/BetaChart";

/** Pisahkan "**judul.** isi" menjadi judul dan isi. */
function pecah(t: string) {
  const m = t.match(/^\*\*(.+?)\*\*\s*(.*)$/);
  return m ? { judul: m[1].replace(/\.$/, ""), isi: m[2] } : { judul: "", isi: t };
}

function Baris({ no, t, link, children, angka, ket, buka }: {
  no: string; t: string; link: { h: string; l: string }; children?: React.ReactNode; angka: string; ket: string; buka?: boolean;
}) {
  const { judul, isi } = pecah(t);
  return (
    <details open={buka} className="group border-b border-line [&_summary::-webkit-details-marker]:hidden">
      <summary className="flex cursor-pointer list-none items-center gap-4 py-5 transition-colors hover:bg-accent/[0.03] sm:gap-6">
        <span className="num w-6 shrink-0 text-[12px] text-subtle group-open:text-accent">{no}</span>
        <span className="min-w-0 flex-1"><span className="block text-[15.5px] font-medium leading-snug sm:text-[17px]">{judul}</span><span className="num mt-1 block text-[13px] text-accent sm:hidden">{angka} <span className="font-sans text-[11.5px] text-subtle">{ket}</span></span></span>
        <span className="hidden shrink-0 text-right sm:block">
          <span className="num block text-[20px] font-medium text-accent">{angka}</span>
          <span className="block text-[11.5px] text-subtle">{ket}</span>
        </span>
        <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-line text-muted transition-transform group-open:rotate-45 group-open:border-accent/60 group-open:text-accent">+</span>
      </summary>
      <div className="grid gap-8 border-l-2 border-accent/70 pb-9 pl-5 pt-1 sm:ml-[34px] lg:grid-cols-[minmax(0,4fr)_minmax(0,7fr)] lg:gap-12">
        <div>
                    <p className="text-[14px] leading-relaxed text-muted"><Md t={isi} /></p>
          <Link href={link.h} className="mt-4 inline-flex items-center gap-1.5 text-[13.5px] text-accent hover:underline">{link.l} <span aria-hidden>&rarr;</span></Link>
        </div>
        <div className="min-w-0">{children}</div>
      </div>
    </details>
  );
}

export default function Page() {
  // ---- terbaik per horizon (data uji)
  type R = { model: string; v: Record<string, Record<string, number>> };
  const rows = (PB.data as unknown as Record<string, R[]>).holdout;
  const mcs = (UJ as unknown as Record<string, { mcs: { h: number; n: number; rw: boolean }[] }>).holdout.mcs;
  const perH = HORIZONS.map((h) => {
    const b = [...rows].sort((a, c) => a.v.TheilU2[String(h)] - c.v.TheilU2[String(h)])[0];
    const m = mcs.find((x) => x.h === h)!;
    return { h, model: b.model, u2: b.v.TheilU2[String(h)], n: m.n, rw: m.rw };
  });
  // ---- fusion mini heatmap
  const z = (FU.split as unknown as Record<string, { grid: Record<string, { z: number[][] }> }>).holdout.grid.semua.z;
  const lo = Math.min(...z.flat()), hi = Math.max(...z.flat());
  const fcells: Cell[][] = z.map((r) => r.map((v) => ({ text: idn(v, 4), strong: v === lo,
    bg: v < 1 ? divergen(0.25 + 0.75 * ((1 - v) / (1 - lo))) : divergen(-0.25 - 0.75 * ((v - 1) / (hi - 1))) })));
  // ---- beta & makro & trading
  const beta = SEN.rows.map((r) => ({ e: r.e, bBull: r.bBull, bCris: r.bCris }));
  const makro = MK.rows.slice(0, 6);
  const maxS = Math.max(...makro.map((r) => -Math.log10(Math.max(r.p, 1e-8))));
  const jb = (JB as unknown as Record<string, { stat: { label: string; nilai: string; ket: string }[]; insight: string[] }>).holdout;
  const tr = jb.stat;
  const T = D.temuan;
  const vsEF = (FU.split as unknown as Record<string, { vsEF: { f: string; turun: number }[]; nKomb: number }>).holdout;
  const lf = vsEF.vsEF.find((x) => x.f === "LF")!;
  const pH = Object.values((KT.granger as { pHolm: Record<string, number> }).pHolm);
  const nMakro = MK.rows.filter((r) => r.p < 0.05).length;

  return (
    <>
      {/* ---------------- hero */}
      <div className="relative">
        <div aria-hidden className="pointer-events-none absolute -left-24 -top-24 h-[380px] w-[620px] rounded-full bg-accent/[0.09] blur-[110px]" />
        <header className="relative pb-10 pt-2">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-accent/30 bg-accent/[0.06] px-3 py-1 text-[12px] text-accent">
            <span className="h-1.5 w-1.5 rounded-full bg-accent" /> Data uji 1 Jan 2025 – 23 Okt 2026
          </div>
          <h1 className="max-w-[860px] text-[34px] font-semibold leading-[1.08] tracking-tight sm:text-[48px]">
            Apa yang bisa dan <span className="text-accent">tidak bisa</span> diramal dari IHSG
          </h1>
          <p className="mt-5 max-w-[620px] text-[16px] leading-relaxed text-muted">
            20 model Temporal Fusion Transformer, 6 horizon, 6 jenis data, dan 14 emiten big-cap.
          </p>
          <div className="mt-7 flex flex-wrap gap-3 text-[13.5px]">
            <Link href="/emiten" className="rounded-md bg-accent px-4 py-2 font-medium text-bg hover:bg-accent/90">Lihat 14 emiten</Link>
            <Link href="/ihsg/prediksi" className="rounded-md border border-line px-4 py-2 text-text hover:border-accent/50 hover:text-accent">Prediksi IHSG</Link>
          </div>
        </header>
      </div>

      <div className="grid grid-cols-2 border-y border-line lg:grid-cols-4">
        {D.stat.map((s, i) => (
          <div key={s.label} className={`px-1 py-6 sm:px-5 ${i % 2 ? "border-l border-line" : ""} ${i === 2 ? "lg:border-l" : ""} ${i >= 2 ? "border-t border-line lg:border-t-0" : ""}`}>
            <div className="num text-[28px] font-medium tracking-tight text-accent sm:text-[32px]">{s.nilai}</div>
            <div className="mt-1.5 text-[13px] leading-snug text-muted">{s.label}</div>
          </div>
        ))}
      </div>

      <section className="py-12">
        <div className="mb-5 text-[15px] font-medium">Ramalan bulanan model terbaik sepanjang data uji</div>
        <HeroChart model={D.best} H={22} />
      </section>

      {/* ---------------- temuan */}
      <div className="mb-2 mt-4 flex items-end justify-between border-b border-line pb-4">
        <div>
          <div className="text-[11.5px] font-medium uppercase tracking-[0.1em] text-accent">Temuan utama</div>
          <div className="mt-1 text-[13.5px] text-subtle">Klik untuk membuka penjelasan dan grafiknya.</div>
        </div>
      </div>
      <Baris no="01" angka={`${idn((1 - D.u2Top[0].u2) * 100, 2)}%`} ket="lebih akurat dari random walk" t={T[0]} link={{ h: "/ihsg/perbandingan", l: "Bandingkan semua model" }}>
        <div className="mb-3 text-[13px] text-subtle">Berapa persen error lebih kecil daripada random walk, rata-rata 6 horizon</div>
        <U2Chart data={D.u2Top} />
      </Baris>

      <Baris no="02" angka={`${perH[5].n} model`} ket="tersisa di H+260" t={T[2]} link={{ h: "/ihsg/uji", l: "Lihat uji statistiknya" }}>
        <div className="overflow-x-auto"><table className="w-full whitespace-nowrap text-[13px]">
          <thead><tr className="border-b border-line text-left text-subtle">
            <th className="py-2 pr-4 font-medium">Horizon</th><th className="pr-4 font-medium">Model terbaik</th>
            <th className="pr-4 text-right font-medium">Theil U2</th><th className="pr-4 text-right font-medium">Sisa di MCS</th><th className="font-medium">Random walk</th>
          </tr></thead>
          <tbody>
            {perH.map((r) => (
              <tr key={r.h} className="border-b border-line/60">
                <td className="py-2.5 pr-4 text-text">{H_LABEL[r.h]}</td>
                <td className="pr-4 text-muted">{r.model}</td>
                <td className={`num pr-4 text-right ${r.u2 < 1 ? "text-accent" : "text-muted"}`}>{idn(r.u2, 4)}</td>
                <td className="pr-4">
                  <div className="flex items-center justify-end gap-2">
                    <div className="h-1.5 w-20 overflow-hidden rounded-full bg-line"><div className="h-full bg-blue" style={{ width: `${(r.n / 27) * 100}%` }} /></div>
                    <span className="num w-6 text-right text-muted">{r.n}</span>
                  </div>
                </td>
                <td className={r.rw ? "text-subtle" : "text-accent"}>{r.rw ? "masih bertahan" : "tersingkir"}</td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="mt-3 text-[12.5px] text-subtle">Sisa di MCS: jumlah model (dari 27) yang tidak bisa disingkirkan sebagai yang terbaik. Makin sedikit, makin jelas juaranya.</p>
      </Baris>

      <Baris no="03" angka={`${lf.turun} / ${vsEF.nKomb}`} ket="error turun dibanding EF" t={T[3]} link={{ h: "/model/fusion", l: "Pelajari 5 strategi fusion" }}>
        <div className="mb-3 text-[13px] text-subtle">Theil U2 rata-rata 6 horizon. Hijau berarti lebih akurat daripada random walk.</div>
        <Heatmap rows={["LSTM", "BiLSTM", "GRU", "BiGRU"]} cols={["EF", "IF", "LF", "CMA", "WF"]} cells={fcells} rowW={64} minCol={64} />
      </Baris>

      <Baris no="04" angka={D.stat[2].nilai} ket="emiten unggul dengan model global" t={T[5]} link={{ h: "/emiten", l: "Buka peta 14 emiten" }}>
        <div className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead><tr className="border-b border-line text-left text-subtle">
              <th className="py-2 pr-4 font-medium">Emiten</th><th className="pr-4 font-medium">Pendekatan terbaik</th>
              <th className="pr-4 text-right font-medium">Theil U2</th><th className="font-medium">Model sendiri</th>
            </tr></thead>
            <tbody>
              {PETA.rows.map((r) => (
                <tr key={r.e} className="border-b border-line/60">
                  <td className="py-2 pr-4"><Link href={`/emiten/profil/${r.e}`} className="num text-text hover:text-accent">{r.e}</Link></td>
                  <td className="pr-4 text-muted">{r.best}</td>
                  <td className={`num pr-4 text-right ${r.u2 < 1 ? "text-accent" : "text-muted"}`}>{idn(r.u2, 4)}</td>
                  <td className={r.sendiri ? "text-accent" : "text-subtle"}>{r.sendiri ? "perlu" : "cukup dari IHSG"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Baris>

      <Baris no="05" angka={D.stat[3].nilai} ket="emiten beta berubah" t={T[6]} link={{ h: "/emiten/sensitivitas", l: "Simulasikan IHSG turun" }}>
        <BetaChart data={beta} />
      </Baris>

      <Baris no="06" angka={WN.stat[1].nilai} ket="emiten white noise" t={T[1]} link={{ h: "/data/white-noise", l: "Lihat uji white noise" }}>
        <div className="grid grid-cols-2 gap-x-8">
          {WN.stat.map((s) => (
            <div key={s.label} className="border-b border-line/60 py-4">
              <div className="num text-[24px] font-medium">{s.nilai}</div>
              <div className="mt-1 text-[13px] text-muted">{s.label}</div>
              <div className="text-[12px] text-subtle">{s.ket}</div>
            </div>
          ))}
        </div>
      </Baris>

      <Baris no="07" angka={`${nMakro}`} ket="faktor signifikan" t={`**Dolar AS dan VIX paling kuat menekan IHSG.** ${MK.insight[0]} ${MK.insight[1]}`} link={{ h: "/model/makro", l: "Lihat semua faktor" }}>
        <div className="mb-3 text-[13px] text-subtle">6 variabel dengan bukti Granger terkuat. Merah: kenaikannya diikuti IHSG turun. Hijau: diikuti IHSG naik.</div>
        <div className="flex flex-col gap-2">
          {makro.map((r) => (
            <div key={r.var} className="grid grid-cols-[170px_1fr_70px] items-center text-[13px]">
              <span className="truncate pr-3 text-muted">{r.nama}</span>
              <div className="h-3.5 rounded-sm" style={{ width: `${(-Math.log10(Math.max(r.p, 1e-8)) / maxS) * 100}%`, background: r.koef > 0 ? "#34d399" : "#f87171" }} />
              <span className="num text-right text-text">{fmtP(r.p)}</span>
            </div>
          ))}
        </div>
      </Baris>

      <Baris no="08" angka={tr[0].nilai} ket="sinyal di atas beli lalu tahan"
        t={`**Jual beli saham dengan sinyal ramalan belum terbukti lebih untung.** ${jb.insight[0]} ${jb.insight[3]}`}
        link={{ h: "/emiten/jual-beli", l: "Coba simulasi per emiten" }}>
        <div className="grid grid-cols-2 gap-x-8">
          {tr.map((x) => (
            <div key={x.label} className="border-b border-line/60 py-4">
              <div className="num text-[24px] font-medium text-accent">{x.nilai}</div>
              <div className="mt-1 text-[13px] text-muted">{x.label}</div>
              <div className="text-[12px] text-subtle">{x.ket}</div>
            </div>
          ))}
        </div>
      </Baris>

      <Baris no="09" angka={`${pH.filter((p) => p < 0.05).length} / ${pH.length}`} ket="pasangan signifikan" t={T[7]} link={{ h: "/emiten/keterkaitan", l: "Lihat keterkaitan antar-emiten" }}>
        <div className="text-[13px] text-muted">Keterkaitan diuji dengan Granger berkontrol IHSG pada 182 pasangan emiten, lalu dikoreksi Holm.</div>
      </Baris>

      <Disclaimer />
    </>
  );
}
