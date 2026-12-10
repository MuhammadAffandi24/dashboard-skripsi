import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Prediksi IHSG" };
export default function Page() {
  return (
    <>
      <Header eyebrow="IHSG" title="Prediksi IHSG" sub="Ramalan IHSG tiap model dibanding nilai aktual sepanjang data uji. Model tidak pernah melihat data ini saat dilatih." />
      <View />
      <Disclaimer />
    </>
  );
}
