"use client";
import { useEffect, useState } from "react";
import { Garis } from "@/components/charts";
import { DataTable, Legend, Note } from "@/components/ui";
import { idn, H_LABEL } from "@/lib/format";

type ErrRow = { model: string; mape: number; poin: number; arah: number | null; n: number; u2: number | null };
type PredFile = { dates: string[]; aktual: (number | null)[]; model: Record<string, { p: (number | null)[]; lo?: (number | null)[]; hi?: (number | null)[] }>; error: ErrRow[] };

const cache = new Map<string, Promise<PredFile>>();
function ambil(tgt: string, H: number) {
  const k = `${tgt}-H${H}`;
  if (!cache.has(k)) cache.set(k, fetch(`/data/pred/${k}.json`).then((r) => r.json()));
  return cache.get(k)!;
}

export default function Prediksi({
  target, H, models, colors, satuan, bandModel,
}: { target: string; H: number; models: string[]; colors: Record<string, string>; satuan: string; bandModel?: string }) {
  const [f, setF] = useState<PredFile | null>(null);
  useEffect(() => {
    let ok = true;
    setF(null);
    ambil(target, H).then((d) => ok && setF(d));
    return () => { ok = false; };
  }, [target, H]);
  if (!f) return <div className="flex h-[420px] items-center justify-center text-[13px] text-subtle">Memuat data...</div>;
  const band = bandModel && f.model[bandModel]?.lo ? bandModel : undefined;
  const data = f.dates.map((d, i) => {
    const o: Record<string, unknown> = { d, aktual: f.aktual[i] };
    for (const m of models) if (f.model[m]) o[m] = f.model[m].p[i];
    if (band) { o.lo = f.model[band].lo![i]; o.hi = f.model[band].hi![i]; }
    return o;
  });
  const err = f.error.filter((r) => models.includes(r.model) || r.model === "RW");
  const best = err[0];
  return (
    <>
      <Legend items={[{ label: `${target} aktual`, color: "#fafafa" }, ...models.filter((m) => f.model[m]).map((m) => ({ label: m, color: colors[m] ?? "#a1a1aa", dash: m === "RW" }))]} />
      <Garis data={data} x="d" h={420} band={band ? { lo: "lo", hi: "hi", color: colors[band] ?? "#34d399" } : undefined}
        series={[{ key: "aktual", label: "Aktual", color: "#fafafa", width: 1.8 },
          ...models.filter((m) => f.model[m]).map((m) => ({ key: m, label: m, color: colors[m] ?? "#a1a1aa", dash: m === "RW", width: 1.4 }))]} />
      <div className="mt-8">
        <div className="mb-3 text-[13px] font-medium">Akurasi pada {H_LABEL[H]}</div>
        <DataTable t={{
          cols: [{ key: "m", label: "Model", fmt: "text" }, { key: "u2", label: "Theil U2", fmt: "num4" },
            { key: "vs", label: "Error dibanding random walk", fmt: "text" },
            { key: "arah", label: "Arah naik/turun tepat (%)", fmt: "num1" },
            { key: "mape", label: "Meleset di harga akhir (%)", fmt: "num2" }],
          rows: err.map((r) => [r.model, r.u2, r.u2 == null ? "–" : r.model === "RW" ? "pembanding" : `${r.u2 < 1 ? "" : "+"}${idn((r.u2 - 1) * 100, 2)}%`, r.arah, r.mape]),
        }} />
        {best && (
          <Note t={best.model === "RW"
            ? `Pada ${H_LABEL[H]}, belum ada pendekatan yang lebih akurat daripada random walk untuk ${target} (Theil U2 semua pendekatan di atas 1).`
            : `Pada ${H_LABEL[H]}, model paling akurat untuk ${target} adalah **${best.model}** dengan Theil U2 ${idn(best.u2, 4)}, artinya error-nya ${idn((1 - (best.u2 ?? 1)) * 100, 2)}% lebih kecil daripada random walk.`} />
        )}
        <details className="group mt-6 border-t border-line pt-4 [&_summary::-webkit-details-marker]:hidden">
          <summary className="flex cursor-pointer list-none items-center gap-3 text-[13.5px] text-muted hover:text-text">
            <span className="flex h-5 w-5 items-center justify-center rounded-full border border-line text-[12px] transition-transform group-open:rotate-45 group-open:border-accent/60 group-open:text-accent">+</span>
            Cara membaca: kenapa H+1 terlihat sangat pas, dan kenapa ada dua ukuran error
          </summary>
          <div className="mt-4 flex max-w-[820px] flex-col gap-3 pl-8 text-[13.5px] leading-relaxed text-muted">
            <p><b>Grafik menunjukkan harga akhir.</b> Titik ramalan di suatu tanggal dihitung dari harga {H} hari bursa sebelumnya, dikali perubahan yang diramal model. Untuk H+1 perubahan yang diramal sangat kecil, jadi garisnya hampir sama dengan harga kemarin dan terlihat menempel. Itu bukan tanda model sangat akurat. Makin panjang horizonnya, titik awal makin jauh dan harga sudah bergerak jauh, sehingga celahnya terlihat.</p>
            <p><b>Theil U2 adalah ukuran utama dashboard ini.</b> Theil U2 membandingkan error ramalan return harian sepanjang jalur hari ke-1 sampai ke-{H} dengan random walk. Ukuran inilah yang dipakai di semua halaman lain dan di semua uji statistik (Diebold-Mariano, Clark-West, MCS). Di bawah 1 berarti lebih akurat daripada random walk.</p>
            <p><b>Meleset di harga akhir</b> hanya melihat satu titik, yaitu harga tepat di hari ke-{H}. Ini ditampilkan sebagai pelengkap. Hasilnya bisa berbeda dengan Theil U2: model yang paling baik menebak jalur harian belum tentu paling dekat di harga akhir, terutama di horizon panjang.</p>
          </div>
        </details>
      </div>
    </>
  );
}
