import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Faktor makro dan Granger" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Cara model bekerja" title="Faktor makro dan Granger" sub="Variabel apa saja yang membantu meramal IHSG beberapa hari ke depan, dan ke arah mana pengaruhnya?" />
      <View />
      <Disclaimer />
    </>
  );
}
