import type { Metadata } from "next";
import { Header } from "@/components/ui";
import Cari from "./Cari";
export const metadata: Metadata = { title: "Glosarium" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Info" title="Glosarium" sub="Arti istilah yang muncul di dashboard, dengan bahasa sehari-hari." />
      <Cari />
    </>
  );
}
