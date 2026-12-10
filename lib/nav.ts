export type NavItem = { href: string; label: string; match?: string };
export const NAV: { group: string; items: NavItem[] }[] = [
  { group: "", items: [{ href: "/", label: "Ringkasan" }] },
  {
    group: "Emiten",
    items: [
      { href: "/emiten", label: "Peta 14 emiten" },
      { href: "/emiten/profil/BBRI", label: "Profil emiten", match: "/emiten/profil" },
      { href: "/emiten/prediksi", label: "Prediksi harga" },
      { href: "/emiten/akurasi", label: "Akurasi 4 pendekatan" },
      { href: "/emiten/sensitivitas", label: "Sensitivitas IHSG" },
      { href: "/emiten/berita", label: "Dampak berita" },
      { href: "/emiten/keterkaitan", label: "Keterkaitan" },
      { href: "/emiten/jual-beli", label: "Simulasi jual beli saham" },
    ],
  },
  {
    group: "IHSG",
    items: [
      { href: "/ihsg/prediksi", label: "Prediksi IHSG" },
      { href: "/ihsg/jalur", label: "Jalur ramalan 1 tahun" },
      { href: "/ihsg/perbandingan", label: "Perbandingan model" },
      { href: "/ihsg/uji", label: "Uji statistik" },
    ],
  },
  { group: "Karakter data", items: [{ href: "/data/white-noise", label: "Uji white noise" }] },
  {
    group: "Cara model bekerja",
    items: [
      { href: "/model/fusion", label: "Strategi fusion" },
      { href: "/model/modalitas", label: "Modalitas" },
      { href: "/model/makro", label: "Faktor makro" },
      { href: "/model/rezim", label: "Rezim pasar" },
      { href: "/model/bobot", label: "Bobot variabel" },
    ],
  },
  { group: "Info", items: [{ href: "/metodologi", label: "Metodologi" }, { href: "/glosarium", label: "Glosarium" }] },
];
