import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Sensitivitas terhadap IHSG" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Sensitivitas terhadap IHSG"
        sub="Seberapa kuat tiap emiten ikut bergerak bersama IHSG, dan apakah kepekaan itu berubah ketika pasar sedang bullish, bearish, atau krisis." />
      <View />
      <Disclaimer />
    </>
  );
}
