import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Prediksi harga emiten" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Prediksi harga emiten" sub="Seberapa dekat ramalan harga dengan harga aktual, untuk tiap pendekatan dan horizon, sepanjang data uji." />
      <View />
      <Disclaimer />
    </>
  );
}
