import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import P from "@/data/emiten_profil.json";
import { Header, Stats, Section, Insight, Bullets, Disclaimer, type Tabel } from "@/components/ui";
import FaktorTabel from "./FaktorTabel";

type Profil = (typeof P)["BBRI"];
const ALL = P as unknown as Record<string, Profil>;
const KODE = Object.keys(ALL);

export function generateStaticParams() {
  return KODE.map((kode) => ({ kode }));
}

export async function generateMetadata({ params }: { params: Promise<{ kode: string }> }): Promise<Metadata> {
  const { kode } = await params;
  return { title: `Profil ${kode}` };
}

export default async function Page({ params }: { params: Promise<{ kode: string }> }) {
  const { kode } = await params;
  const p = ALL[kode];
  if (!p) notFound();
  return (
    <>
      <div className="mb-7 flex flex-wrap gap-1.5">
        {KODE.map((k) => (
          <Link key={k} href={`/emiten/profil/${k}`}
            className={`num rounded-md border px-2.5 py-1 text-[12px] ${k === kode ? "border-subtle bg-line text-text" : "border-line text-muted hover:text-text"}`}>
            {k}
          </Link>
        ))}
      </div>
      <Header eyebrow={`Profil emiten · sektor ${p.sektor}`} title={`${p.e} · ${p.nama}`}
        sub="Di mana ramalan emiten ini bisa dipercaya, di mana tidak, dan apa yang memengaruhinya." />
      <Stats items={p.stat} />
      <Section title="Ringkasan">
        <Insight items={p.ringkasan} title="Intinya" />
      </Section>
      <Section title="Lebih baik, lebih buruk, dan dampaknya">
        <div className="grid gap-x-12 gap-y-9 md:grid-cols-2">
          <Bullets title={`Di mana ramalan ${p.e} lebih baik`} items={p.baik} kosong="Tidak ada pendekatan yang signifikan lebih akurat daripada pembandingnya." />
          <Bullets title={`Di mana ramalan ${p.e} lebih buruk`} items={p.buruk} kosong="Tidak ada pendekatan yang signifikan lebih buruk." />
          <Bullets title={`Hubungan ${p.e} dengan IHSG`} items={p.dampak} />
          <Bullets title={`Dampak berita ke ${p.e}`} items={p.berita} />
        </div>
      </Section>
      {p.faktor && (
        <Section title="Semua uji untuk emiten ini" baca="Satu baris satu uji. Signifikan berarti p-value di bawah 0,05. Kolom terakhir menunjukkan apa yang terpengaruh.">
          <FaktorTabel t={p.faktor as Tabel} />
        </Section>
      )}
      <Section title="Lihat lebih rinci">
        <div className="flex flex-wrap gap-x-6 gap-y-2 text-[13.5px]">
          {[["/emiten/prediksi", "Prediksi harga"], ["/emiten/akurasi", "Akurasi 4 pendekatan"], ["/emiten/sensitivitas", "Sensitivitas IHSG"],
            ["/emiten/berita", "Dampak berita"], ["/emiten/keterkaitan", "Keterkaitan antar-emiten"]].map(([h, l]) => (
            <Link key={h} href={`${h}?e=${p.e}`} className="text-accent hover:underline">{l}</Link>
          ))}
        </div>
      </Section>
      <Disclaimer />
    </>
  );
}
