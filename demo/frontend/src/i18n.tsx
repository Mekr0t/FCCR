import { createContext, useContext } from "react";

export type Locale = "en" | "sk";

export interface Dict {
  htmlLang: string;
  numberLocale: string;
  dateLocale: string;
  switchLabel: string;
  switchTo: { en: string; sk: string };
  title: string;
  tag: string;
  leadPool: (n: string, langs: number | null) => string;
  leadPlain: string;
  queryLabel: string;
  placeholder: string;
  tryLabel: string;
  examples: string[];
  langFilter: string;
  allLanguages: string;
  submit: string;
  searching: string;
  hint: (min: number) => string;
  statusSearching: string;
  noResultsTitle: string;
  noResultsText: string;
  resultsTitle: string;
  rankLabel: (n: number) => string;
  unknownDate: string;
  unknownLang: string;
  langTitle: string;
  unknownSource: string;
  noLink: string;
  openCheck: string;
  scoreInfo: string;
  scoreInfoShort: string;
  levels: { high: string; mid: string; low: string };
  howTitle: string;
  steps: { title: string; text: string }[];
  anyLanguageNote: string;
  footer: string;
  github: string;
  feedback: string;
  latency: (total: number, enc: number, srch: number) => string;
  errors: { network: string; e422: string; e429: string; e503: string; other: (s: number) => string };
  langNames: Record<string, string>;
}

const en: Dict = {
  htmlLang: "en",
  numberLocale: "en-GB",
  dateLocale: "en-GB",
  switchLabel: "Interface language",
  switchTo: { en: "English", sk: "Slovak" },
  title: "Fact-check claim search",
  tag: "SemEval-2025 · Task 7",
  leadPool: (n, l) =>
    `Paste a claim from social media and find existing fact-checks among ${n} fact-checks${l ? ` in ${l} languages` : ""}.`,
  leadPlain: "Paste a claim from social media and find existing fact-checks.",
  queryLabel: "Claim or post",
  placeholder: "Paste text here, e.g. a claim from social media…",
  tryLabel: "Try:",
  examples: [
    "Vaccines against COVID-19 cause infertility",
    "5G towers spread the coronavirus",
    "Climate change is a hoax",
    "Drinking hot water cures COVID-19",
    "Bill Gates wants to microchip people through vaccines",
  ],
  langFilter: "Fact-check language",
  allLanguages: "all languages",
  submit: "Find fact-checks",
  searching: "Searching…",
  hint: (min) => `Enter submits, Shift+Enter inserts a new line. Minimum ${min} characters.`,
  statusSearching: "Searching for the most similar fact-checks…",
  noResultsTitle: "No results",
  noResultsText: "No fact-check was found for the selected language. Try “all languages”.",
  resultsTitle: "Most similar fact-checks",
  rankLabel: (n) => `Rank ${n}`,
  unknownDate: "unknown date",
  unknownLang: "unknown language",
  langTitle: "Fact-check language",
  unknownSource: "source without a public link",
  noLink: "no public link",
  openCheck: "Open fact-check",
  scoreInfo: "Score is semantic (cosine) similarity between the query and the fact-check, not a measure of truthfulness.",
  scoreInfoShort: "Semantic similarity of the query and the fact-check, not a measure of truthfulness.",
  levels: { high: "very similar", mid: "similar", low: "weaker match" },
  howTitle: "How it works",
  steps: [
    { title: "Paste a claim", text: "Copy the text of a post or claim in any language." },
    { title: "The model finds similar ones", text: "Semantic search returns the most similar existing fact-checks." },
    { title: "Open the fact-check", text: "The link takes you to the original fact-checker." },
  ],
  anyLanguageNote:
    "You can write the query in any language, including Slovak. The model matches meaning across languages, and results are existing fact-checks in their original language (the pool contains no Slovak fact-checks, so a Slovak query returns fact-checks in other languages).",
  footer:
    "SemEval-2025 Task 7 project (NLP course), a demo for educational purposes. Fact-check texts are not shown for licence reasons; links lead to the original fact-checkers. The score is semantic similarity, not proof of truthfulness.",
  github: "GitHub",
  feedback: "Give feedback",
  latency: (t, e, s) => `response time ${t} ms (encoding ${e} ms, search ${s} ms)`,
  errors: {
    network: "Could not connect to the server.",
    e422: "The query must be 3 to 1000 characters long.",
    e429: "Too many requests per minute. Please wait a moment and try again.",
    e503: "The server is busy right now. Please try again shortly.",
    other: (s) => `The server returned an error (HTTP ${s}). Please try again later.`,
  },
  langNames: {
    eng: "English", spa: "Spanish", por: "Portuguese", ara: "Arabic", tur: "Turkish", hin: "Hindi",
    "hi-Latn": "Hindi (Latin script)", pol: "Polish", deu: "German", fra: "French", msa: "Malay", tha: "Thai",
  },
};

const sk: Dict = {
  htmlLang: "sk",
  numberLocale: "sk-SK",
  dateLocale: "sk-SK",
  switchLabel: "Jazyk rozhrania",
  switchTo: { en: "angličtina", sk: "slovenčina" },
  title: "Vyhľadávanie overených tvrdení",
  tag: "SemEval-2025 · Task 7",
  leadPool: (n, l) =>
    `Vložte tvrdenie zo sociálnych sietí a nájdite existujúce overenia faktov medzi ${n} overeniami${l ? ` v ${l} jazykoch` : ""}.`,
  leadPlain: "Vložte tvrdenie zo sociálnych sietí a nájdite existujúce overenia faktov.",
  queryLabel: "Tvrdenie alebo príspevok",
  placeholder: "Sem vložte text, napr. tvrdenie zo sociálnej siete…",
  tryLabel: "Skúste:",
  examples: [
    "Očkovanie proti COVID-19 spôsobuje neplodnosť",
    "5G vysielače šíria koronavírus",
    "Klimatické zmeny sú podvod",
    "Pitie horúcej vody lieči COVID-19",
    "Bill Gates chce čipovať ľudí cez vakcíny",
  ],
  langFilter: "Jazyk overenia",
  allLanguages: "všetky jazyky",
  submit: "Hľadať overenia",
  searching: "Hľadám…",
  hint: (min) => `Enter odošle dopyt, Shift+Enter vloží nový riadok. Minimálne ${min} znaky.`,
  statusSearching: "Hľadám najpodobnejšie overenia…",
  noResultsTitle: "Žiadne výsledky",
  noResultsText: "Pre zvolený jazyk sa nenašlo žiadne overenie. Skúste zvoliť „všetky jazyky“.",
  resultsTitle: "Najpodobnejšie overenia",
  rankLabel: (n) => `Poradie ${n}`,
  unknownDate: "neznámy dátum",
  unknownLang: "jazyk neznámy",
  langTitle: "Jazyk overenia",
  unknownSource: "zdroj bez verejného odkazu",
  noLink: "bez verejného odkazu",
  openCheck: "Otvoriť overenie",
  scoreInfo: "Skóre je sémantická (kosínusová) podobnosť dopytu a overenia, nie miera pravdivosti.",
  scoreInfoShort: "Sémantická podobnosť dopytu a overenia, nie miera pravdivosti.",
  levels: { high: "veľmi podobné", mid: "podobné", low: "slabšia zhoda" },
  howTitle: "Ako to funguje",
  steps: [
    { title: "Vložte tvrdenie", text: "Skopírujte text príspevku alebo tvrdenia v ľubovoľnom jazyku." },
    { title: "Model nájde podobné", text: "Sémantické vyhľadávanie vráti najpodobnejšie už overené tvrdenia." },
    { title: "Otvorte overenie", text: "Odkaz vás privedie k pôvodnému fact-checkerovi." },
  ],
  anyLanguageNote:
    "Dopyt môžete napísať v ľubovoľnom jazyku, aj po slovensky. Model porovnáva význam naprieč jazykmi a výsledkom sú existujúce overenia v pôvodnom jazyku (v zbierke nie sú slovenské overenia, preto slovenský dopyt vráti overenia v iných jazykoch).",
  footer:
    "Projekt SemEval-2025 Task 7 (predmet NLP), demo pre vzdelávacie účely. Texty overení sa z licenčných dôvodov nezobrazujú; odkazy vedú na pôvodných fact-checkerov. Skóre je sémantická podobnosť, nie dôkaz pravdivosti.",
  github: "GitHub",
  feedback: "Dať spätnú väzbu",
  latency: (t, e, s) => `odozva ${t} ms (kódovanie ${e} ms, hľadanie ${s} ms)`,
  errors: {
    network: "Nepodarilo sa spojiť so serverom.",
    e422: "Dopyt musí mať 3 až 1000 znakov.",
    e429: "Príliš veľa dopytov za minútu. Počkajte chvíľu a skúste to znova.",
    e503: "Server je momentálne vyťažený. Skúste to prosím o chvíľu.",
    other: (s) => `Server vrátil chybu (HTTP ${s}). Skúste to prosím neskôr.`,
  },
  langNames: {
    eng: "angličtina", spa: "španielčina", por: "portugalčina", ara: "arabčina", tur: "turečtina", hin: "hindčina",
    "hi-Latn": "hindčina (latinka)", pol: "poľština", deu: "nemčina", fra: "francúzština", msa: "malajčina", tha: "thajčina",
  },
};

export const DICTS: Record<Locale, Dict> = { en, sk };
const KEY = "ui-locale";

export function initialLocale(): Locale {
  try {
    const v = localStorage.getItem(KEY);
    if (v === "en" || v === "sk") return v;
  } catch {
    /* storage unavailable */
  }
  return "en";
}

export function saveLocale(l: Locale) {
  try {
    localStorage.setItem(KEY, l);
  } catch {
    /* ignore */
  }
}

export const I18nContext = createContext<Dict>(en);
export const useT = () => useContext(I18nContext);
