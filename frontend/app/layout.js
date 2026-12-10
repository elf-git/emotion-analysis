import { Geist, Geist_Mono, Plus_Jakarta_Sans } from "next/font/google";
import RootScale from "./components/lumora/RootScale";
import "./globals.css";
import "./lumora.css";
import "./design.css";

// Plus Jakarta Sans for headings, Geist for interface and body text, Geist Mono for figures
const display = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["500", "600", "700"],
  display: "swap",
  variable: "--font-jakarta",
});

const sans = Geist({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-geist",
});

const mono = Geist_Mono({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-geist-mono",
});

export const metadata = {
  title: "MoodLens | Multimodal Emotion Analysis",
  description: "MoodLens reads emotion in film scenes from dialogue, voice and facial expression, and explains every result.",
};

export const viewport = {
  themeColor: "#0e0e10",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${display.variable} ${sans.variable} ${mono.variable}`}>
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        {/* The Latin fonts have no Indic glyphs, so transcripts in Hindi, Malayalam and Tamil fall back to Noto Sans */}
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
