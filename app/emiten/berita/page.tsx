import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Dampak berita" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Dampak berita ke emiten"
        sub="Apakah berita yang sangat positif atau sangat negatif tentang sebuah emiten diikuti pergerakan harga yang tidak biasa, dan seberapa besar berita itu diperhatikan model." />
      <View />
      <Disclaimer />
    </>
  );
}
