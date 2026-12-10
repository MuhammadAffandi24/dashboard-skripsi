"use client";
import { useState } from "react";

const ISTILAH: [string, string][] = [
  ["Random walk (RW)", "Tebakan paling sederhana: harga besok sama dengan harga hari ini. Kalau model tidak bisa mengalahkan tebakan ini, model belum berguna."],
  ["Theil U2", "Error model dibagi error random walk. Di bawah 1 berarti model lebih akurat daripada random walk; 0,99 berarti error-nya 1% lebih kecil."],
  ["Error", "Selisih antara ramalan dan nilai sebenarnya. Makin kecil makin baik."],
  ["RMSE dan MAE", "Dua cara merata-ratakan error. RMSE lebih menghukum error yang besar, MAE memperlakukan semua error sama."],
  ["MAPE", "Rata-rata meleset dalam persen terhadap harga sebenarnya."],
  ["Log-return", "Perubahan harga dalam bentuk logaritma, kira-kira sama dengan persentase perubahan harga untuk perubahan kecil."],
  ["Horizon (H+n)", "Berapa hari bursa ke depan yang diramal. H+1 = besok, H+22 = sekitar sebulan, H+260 = sekitar setahun."],
  ["P10 sampai P90", "Rentang ramalan. Model memperkirakan 80% kemungkinan nilai sebenarnya ada di dalam rentang ini."],
  ["White noise", "Deret yang benar-benar acak: tidak ada pola dari masa lalu yang bisa dipakai menebak masa depan. Kalau return sebuah saham white noise, model apa pun sulit mengalahkan random walk."],
  ["Ljung-Box", "Uji apakah return hari ini berkorelasi dengan return hari-hari sebelumnya. Signifikan berarti bukan white noise."],
  ["ARCH-LM", "Uji apakah volatilitas berkelompok: hari bergejolak cenderung diikuti hari bergejolak."],
  ["BDS", "Uji apakah masih ada pola nonlinear yang tidak tertangkap model linear."],
  ["Uji Runs", "Uji apakah urutan naik dan turun acak."],
  ["Jarque-Bera", "Uji apakah distribusi return normal. Signifikan berarti ekornya tebal: kejadian ekstrem lebih sering daripada perkiraan distribusi normal."],
  ["Variance ratio", "Membandingkan varians return beberapa hari dengan varians harian. Di atas 1 berarti momentum (melanjutkan arah), di bawah 1 berarti mean reversion (berbalik arah)."],
  ["Stasioner", "Ciri statistik data (rata-rata, varians) tidak berubah seiring waktu. Return biasanya stasioner, harga biasanya tidak."],
  ["Beta", "Seberapa kuat sebuah saham ikut bergerak bersama IHSG. Beta 1,5 berarti saat IHSG naik 1%, saham rata-rata naik 1,5%."],
  ["Rezim pasar", "Kondisi pasar: Bullish (cenderung naik dan tenang), Bearish (cenderung turun), Krisis (bergejolak tajam)."],
  ["Signifikan", "Hasilnya cukup kuat sehingga kecil kemungkinan muncul karena kebetulan. Di dashboard ini, p-value di bawah 0,05."],
  ["p-value", "Peluang melihat hasil seperti ini kalau sebenarnya tidak ada efek. Makin kecil, makin kuat buktinya."],
  ["Koreksi Holm", "Penyesuaian p-value ketika banyak uji dilakukan sekaligus, supaya temuan kebetulan tidak ikut dianggap signifikan."],
  ["Uji Granger", "Menguji apakah data X di masa lalu membantu meramal Y, di luar informasi masa lalu Y sendiri. Bukan bukti sebab-akibat langsung."],
  ["Event study", "Melihat apakah harga bergerak tidak biasa di sekitar suatu kejadian, misalnya berita yang sangat positif."],
  ["CAR", "Cumulative abnormal return: total return tidak biasa yang terkumpul selama beberapa hari setelah kejadian."],
  ["Model Confidence Set (MCS)", "Himpunan model yang tidak bisa disingkirkan sebagai yang terbaik. Model yang tersingkir terbukti kalah."],
  ["Temporal Fusion Transformer (TFT)", "Model deep learning untuk data deret waktu yang bisa memakai banyak jenis data sekaligus dan menunjukkan variabel mana yang diperhatikan."],
  ["Encoder (LSTM, BiLSTM, GRU, BiGRU)", "Bagian model yang membaca urutan data masa lalu. Versi Bi (dua arah) membaca urutan dari depan dan dari belakang."],
  ["Modalitas", "Jenis data: harga, makro, teknikal, sentimen, rezim, dan teks berita."],
  ["Fusion", "Cara menggabungkan beberapa modalitas di dalam model. Ada lima cara yang dibandingkan: EF, IF, LF, CMA, dan WF."],
  ["Cross-Modal Attention (CMA)", "Fusion di mana teks berita menjadi query (Q) dan lima modalitas lain menjadi key dan value (K, V): teks memilih informasi mana yang relevan."],
  ["Variable Selection Network (VSN)", "Bagian TFT yang memberi bobot ke tiap variabel. Bobotnya bisa dibaca sebagai seberapa besar perhatian model ke variabel itu."],
  ["Permutation importance", "Mengacak satu modalitas lalu melihat apakah ramalan memburuk. Kalau memburuk, model memang memakai modalitas itu."],
  ["Ablasi", "Melatih ulang model tanpa satu modalitas untuk melihat apakah modalitas itu membantu."],
  ["TopDown", "Meramal emiten dari ramalan IHSG dikali beta emiten."],
  ["Model Global", "Satu model untuk meramal IHSG dan 14 emiten sekaligus."],
  ["Beli lalu tahan", "Membeli saham di awal periode lalu menahannya sampai akhir tanpa jual beli. Dipakai sebagai pembanding simulasi jual beli saham."],
  ["Simulasi jual beli saham", "Membeli saham ketika ramalan return emiten positif dan menjual ketika negatif, dengan biaya 0,15% beli dan 0,25% jual."],
  ["Sharpe ratio", "Return dibagi risiko. Makin tinggi makin baik."],
  ["Maximum drawdown (MDD)", "Penurunan terdalam nilai investasi dari titik tertinggi sebelumnya."],
  ["Walk-forward", "Cara validasi yang selalu melatih dengan data lama dan menguji dengan data sesudahnya, seperti kondisi nyata."],
];

export default function Cari() {
  const [q, setQ] = useState("");
  const list = ISTILAH.filter(([k, v]) => !q || (k + v).toLowerCase().includes(q.toLowerCase()));
  return (
    <>
      <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Cari istilah" className="mb-8 h-9 w-full max-w-sm px-3 text-[13.5px]" />
      <dl className="flex flex-col">
        {list.map(([k, v]) => (
          <div key={k} className="grid gap-1 border-b border-line/60 py-4 md:grid-cols-[260px_1fr]">
            <dt className="text-[14px] font-medium">{k}</dt>
            <dd className="text-[14px] leading-relaxed text-muted">{v}</dd>
          </div>
        ))}
        {!list.length && <p className="text-[13.5px] text-subtle">Tidak ada istilah yang cocok.</p>}
      </dl>
    </>
  );
}
