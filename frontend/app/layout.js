import { Onest } from "next/font/google";
import RootScale from "./components/lumora/RootScale";
import "./globals.css";
import "./lumora.css";

const onest = Onest({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  display: "swap",
  variable: "--font-onest",
});

export const metadata = {
  title: "MoodLens | Multimodal Emotion Analysis",
  description: "MoodLens reads emotion in film scenes from dialogue, voice and facial expression, and explains every result.",
};

export const viewport = {
  themeColor: "#0a0a0a",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={onest.variable}>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        {/* Onest has no Indic glyphs, so transcripts in Hindi, Malayalam and Tamil fall back to Noto Sans */}
        <link
          href="https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;700&family=Noto+Sans+Malayalam:wght@400;600;700&family=Noto+Sans+Tamil:wght@400;600;700&display=swap"
          rel="stylesheet"
        />
      </head>
      <body>
        <RootScale />
        {children}
      </body>
    </html>
  );
}
