import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Modalitas: memperbaiki atau memperburuk" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Cara model bekerja" title="Modalitas: memperbaiki atau memperburuk" sub="Kalau satu jenis data ditambahkan ke model, apakah ramalan IHSG jadi lebih baik, lebih buruk, atau sama saja? Dan apakah model benar-benar memakainya?" />
      <View />
      <Disclaimer />
    </>
  );
}
