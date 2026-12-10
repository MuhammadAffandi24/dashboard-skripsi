import { Fragment } from "react";
import { fmtCell } from "@/lib/format";

/** Teks dengan **tebal** ala markdown. */
export function Md({ t }: { t: string }) {
  const parts = t.split(/(\*\*[^*]+\*\*)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("**") && p.endsWith("**") ? <b key={i}>{p.slice(2, -2)}</b> : <Fragment key={i}>{p}</Fragment>
      )}
    </>
  );
}

export function Header({ eyebrow, title, sub }: { eyebrow: string; title: string; sub?: string }) {
  return (
    <header className="mb-9">
      <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-accent/30 bg-accent/[0.06] px-3 py-1 text-[11.5px] font-medium uppercase tracking-[0.08em] text-accent">
        <span className="h-1.5 w-1.5 rounded-full bg-accent shadow-[0_0_8px_#34d399]" />{eyebrow}
      </div>
      <h1 className="text-[28px] font-semibold leading-tight tracking-tight sm:text-[34px]">{title}</h1>
      <div className="mt-4 h-[2px] w-14 rounded-full bg-gradient-to-r from-accent to-transparent" />
      {sub && <p className="mt-3 max-w-[760px] text-[15px] leading-relaxed text-muted">{sub}</p>}
    </header>
  );
}

export type StatT = { label: string; nilai: string; ket?: string };
export function Stats({ items }: { items: StatT[] }) {
  return (
    <div className="mb-10 grid grid-cols-2 gap-3 lg:grid-cols-4">
      {items.map((s) => (
        <div key={s.label} className="relative overflow-hidden rounded-lg border border-line bg-surface/80 px-4 py-4 before:absolute before:inset-x-0 before:top-0 before:h-px before:bg-gradient-to-r before:from-accent/70 before:via-accent/20 before:to-transparent">
          <div className="text-[12.5px] leading-snug text-muted">{s.label}</div>
          <div className="num mt-2 text-[22px] font-medium leading-tight tracking-tight text-accent sm:text-[24px]">{s.nilai}</div>
          {s.ket && <div className="mt-1.5 text-[12px] leading-snug text-subtle">{s.ket}</div>}
        </div>
      ))}
    </div>
  );
}

export function Section({ title, baca, children, id }: { title: string; baca?: string; children: React.ReactNode; id?: string }) {
  return (
    <section id={id} className="mb-12 border-t border-line pt-7">
      <h2 className="flex items-center gap-2.5 text-[18px] font-semibold tracking-tight"><span className="h-4 w-[3px] rounded-full bg-accent" />{title}</h2>
      {baca && <p className="mt-1.5 max-w-[820px] text-[13.5px] leading-relaxed text-subtle">{baca}</p>}
      <div className="mt-5">{children}</div>
    </section>
  );
}

/** Daftar insight bernomor, judul "Apa artinya". */
export function Insight({ items, title = "Apa artinya" }: { items: string[]; title?: string }) {
  if (!items.length) return null;
  return (
    <div className="mt-6">
      <div className="mb-3 text-[11.5px] font-medium uppercase tracking-[0.1em] text-accent">{title}</div>
      <ol className="flex flex-col gap-3">
        {items.map((t, i) => (
          <li key={i} className="flex gap-4 text-[14.5px] leading-relaxed text-muted">
            <span className="num mt-[3px] shrink-0 text-[12px] text-accent/80">{String(i + 1).padStart(2, "0")}</span>
            <span>
              <Md t={t} />
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** Satu kalimat kesimpulan di bawah grafik. */
export function Note({ t, warn }: { t: string; warn?: boolean }) {
  if (!t) return null;
  return (
    <p className={`mt-5 border-l-2 pl-4 text-[14.5px] leading-relaxed text-muted ${warn ? "border-amber" : "border-accent"}`}>
      <Md t={t} />
    </p>
  );
}

export function Bullets({ title, items, kosong }: { title: string; items: string[]; kosong?: string }) {
  return (
    <div>
      <div className="mb-2 text-[13px] font-medium text-text">{title}</div>
      <ul className="flex flex-col gap-2">
        {(items.length ? items : [kosong ?? "Tidak ada."]).map((t, i) => (
          <li key={i} className="flex gap-3 text-[14px] leading-relaxed text-muted">
            <span className="mt-[9px] h-1 w-1 shrink-0 rounded-full bg-accent" />
            <span>
              <Md t={t} />
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export type Tabel = { cols: { key: string; label: string; fmt: string }[]; rows: unknown[][] };
export function DataTable({ t, max, dense }: { t: Tabel; max?: number; dense?: boolean }) {
  const rows = max ? t.rows.slice(0, max) : t.rows;
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-[13px]">
        <thead>
          <tr className="border-b border-accent/25">
            {t.cols.map((c) => (
              <th key={c.key} className={`whitespace-nowrap py-2 pr-5 font-medium text-subtle ${c.fmt === "text" || c.fmt === "yn" ? "text-left" : "text-right"}`}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-line/60 transition-colors hover:bg-accent/[0.04]">
              {t.cols.map((c, j) => {
                const v = r[j];
                if (c.fmt === "yn") {
                  const ya = String(v).toLowerCase().startsWith("y");
                  return (
                    <td key={j} className={`${dense ? "py-1.5" : "py-2.5"} pr-5 ${ya ? "text-accent" : "text-subtle"}`}>
                      {String(v ?? "–")}
                    </td>
                  );
                }
                const isNum = c.fmt !== "text";
                const sig = c.fmt === "p" && typeof v === "number" && v < 0.05;
                return (
                  <td
                    key={j}
                    className={`${dense ? "py-1.5" : "py-2.5"} pr-5 ${isNum ? "num text-right" : "text-left"} ${
                      sig ? "text-accent" : j === 0 ? "text-text" : "text-muted"
                    }`}
                  >
                    {fmtCell(v, c.fmt)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Disclaimer() {
  return (
    <p className="mt-14 border-t border-line pt-5 text-[12.5px] leading-relaxed text-subtle">
      Dashboard ini alat bantu analisis hasil penelitian dengan data uji 1 Januari 2025 sampai 23 Oktober 2026. Isinya bukan rekomendasi
      investasi; keputusan jual dan beli tetap ada di tangan pengguna.
    </p>
  );
}

export function Legend({ items }: { items: { label: string; color: string; dash?: boolean }[] }) {
  return (
    <div className="mb-3 flex flex-wrap gap-x-5 gap-y-1.5 text-[12.5px] text-muted">
      {items.map((it) => (
        <span key={it.label} className="flex items-center gap-2">
          <span
            className="inline-block h-[2px] w-4"
            style={{ background: it.dash ? `repeating-linear-gradient(90deg, ${it.color} 0 4px, transparent 4px 7px)` : it.color }}
          />
          {it.label}
        </span>
      ))}
    </div>
  );
}
