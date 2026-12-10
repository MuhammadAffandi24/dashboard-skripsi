import type { Metadata } from "next";
import D from "@/data/metodologi.json";
import M from "@/data/meta.json";
import { Header, Section, DataTable, Disclaimer, type Tabel } from "@/components/ui";

export const metadata: Metadata = { title: "Metodologi" };

const UJI = [
  ["Diebold-Mariano (HLN, koreksi Holm)", "Apakah dua model berbeda akurasinya secara nyata?"],
  ["Clark-West", "Apakah model lebih akurat daripada random walk?"],
  ["Model Confidence Set 90%", "Model mana yang tidak bisa disingkirkan sebagai yang terbaik?"],
  ["SPA Hansen", "Adakah satu saja model yang lebih baik dari random walk?"],
  ["Giacomini-White", "Apakah keunggulan model sama di semua rezim?"],
  ["Permutation importance", "Apakah model benar-benar memakai sebuah modalitas?"],
  ["Wald", "Apakah beta emiten berubah antarrezim?"],
  ["Engle-Granger", "Apakah harga emiten terkunci dengan IHSG dalam jangka panjang?"],
  ["Event study", "Apakah berita ekstrem diikuti return yang tidak biasa?"],
  ["Granger (HAC)", "Apakah sebuah variabel membantu meramal variabel lain?"],
  ["Ljung-Box, ARCH-LM, BDS, Runs, Jarque-Bera, variance ratio", "Apakah return acak (white noise), dan pola apa yang tersisa?"],
  ["ADF, KPSS, Phillips-Perron", "Apakah data stasioner?"],
  ["Kupiec dan Christoffersen", "Apakah rentang P10 sampai P90 sudah pas?"],
  ["Jobson-Korkie-Memmel", "Apakah Sharpe strategi jual beli saham berbeda dari beli lalu tahan?"],
];

function Blok({ judul, children }: { judul: string; children: React.ReactNode }) {
  return (
    <div className="grid gap-2 border-b border-line/60 py-4 md:grid-cols-[200px_1fr]">
      <div className="text-[13.5px] font-medium">{judul}</div>
      <div className="text-[14px] leading-relaxed text-muted">{children}</div>
    </div>
  );
}

export default function Page() {
  const pd = M.pendDesk as Record<string, string>;
  const fd = M.fusionDesk as Record<string, string>;
  return (
    <>
      <Header eyebrow="Info" title="Metodologi" sub="Data apa yang dipakai, bagaimana model dilatih, dan bagaimana hasilnya diuji." />
      <Section title="Data">
        <Blok judul="Periode">Data harian 2015 sampai 2026. Validasi walk-forward 10 fold (2020 sampai 2024). <b>Data uji: 1 Januari 2025 sampai 23 Oktober 2026</b>, sekitar 473 hari bursa yang tidak pernah dilihat model saat dilatih.</Blok>
        <Blok judul="Enam modalitas">Harga (IHSG dan 14 emiten big-cap); makro global (minyak WTI, emas, kurs rupiah, indeks dolar AS, obligasi AS 10 tahun, VIX); indikator teknikal; sentimen berita (IndoBERT dan FinBERT, berita setelah pukul 16.00 WIB dihitung untuk hari berikutnya); rezim pasar (Hidden Markov Model); isi teks berita (embedding MiniLM).</Blok>
        <Blok judul="Target">Log-return IHSG untuk enam horizon: 1, 5, 22, 65, 130, dan 260 hari bursa ke depan.</Blok>
      </Section>
      <Section title="Model">
        <Blok judul="Temporal Fusion Transformer">4 encoder (LSTM, BiLSTM, GRU, BiGRU) × 5 strategi fusion, total <b>20 model</b>. Hyperparameter tiap encoder dicari dengan Optuna dan Bayesian Optimization (50 percobaan, 10 fold); kelima fusion dalam satu encoder memakai hyperparameter yang sama.</Blok>
        <Blok judul="Pembanding">Random walk, rata-rata historis, ARIMA, dan empat RNN tanpa fusion.</Blok>
        <Blok judul="Keluaran">Ramalan median (P50) dan rentang P10 sampai P90.</Blok>
        {Object.entries(fd).map(([k, v]) => <Blok key={k} judul={`Fusion ${k}`}>{v}</Blok>)}
        {["TopDown", "TopDown-Rezim", "Individual", "Global"].map((k) => <Blok key={k} judul={`Emiten: ${k}`}>{pd[k]}</Blok>)}
      </Section>
      <Section title="Uji yang dipakai" baca="Semua uji memakai taraf 5%.">
        {UJI.map(([u, q]) => <Blok key={u} judul={u}>{q}</Blok>)}
      </Section>
      <Section title="Konfigurasi 20 model">
        <DataTable t={D.cfg as Tabel} dense />
      </Section>
      <Section title="Batasan">
        <ul className="flex list-disc flex-col gap-2 pl-5 text-[14px] leading-relaxed text-muted">
          <li>Hasil berlaku untuk periode data uji. Pasar yang berubah drastis bisa mengubah peringkat model.</li>
          <li>Simulasi jual beli saham sudah memotong biaya 0,15% beli dan 0,25% jual, tetapi belum menghitung dividen.</li>
          <li>Bobot perhatian model (VSN dan attention) bersifat deskriptif, bukan bukti sebab-akibat.</li>
          <li>Analisis keterkaitan antar-emiten adalah analisis tambahan dari data harga yang sama.</li>
        </ul>
      </Section>
      <Section title="Kontribusi untuk SDGs">
        <Blok judul="SDG 8">Memperkuat literasi dan kualitas keputusan ekonomi masyarakat.</Blok>
        <Blok judul="SDG 9">Penerapan deep learning dan Explainable AI pada infrastruktur analisis pasar modal.</Blok>
      </Section>
      <p className="mt-10 text-[13px] leading-relaxed text-subtle">
        Muhammad Muflih Affandi (L0223030). Pembimbing: Muhammad Fahmy Nadhif, S.Kom., M.T. dan Prof. Dr. Techn. Dewi Wisnu Wardani, S.Kom., M.S.
        Program Studi Sains Data, Fakultas Teknologi Informasi dan Sains Data, Universitas Sebelas Maret.
      </p>
      <Disclaimer />
    </>
  );
}
