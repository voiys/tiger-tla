/**
 * Chapter completion badges (`PASS`), persisted in localStorage. Read/write
 * only at runtime (never at module scope). Storage failures are logged, not
 * hidden: the badge then lasts for this page view only.
 */
import { LEARN_CHAPTER_SLUGS } from "../../../contracts.ts";

export const LEARN_PROGRESS_KEY = "tiger-tla-learn-progress" as const;

const isSlug = (value: unknown): value is string =>
  typeof value === "string" && (LEARN_CHAPTER_SLUGS as ReadonlyArray<string>).includes(value);

let memory: ReadonlyArray<string> = [];

export const readCompleted = (): ReadonlyArray<string> => {
  try {
    const raw = window.localStorage.getItem(LEARN_PROGRESS_KEY);
    if (raw === null) return memory;
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      console.warn(`[tiger-tla learn] ignoring malformed ${LEARN_PROGRESS_KEY} value`, raw);
      return memory;
    }
    memory = parsed.filter(isSlug);
    return memory;
  } catch (error) {
    console.warn("[tiger-tla learn] could not read chapter progress from localStorage:", error);
    return memory;
  }
};

export const markCompleted = (slug: string): ReadonlyArray<string> => {
  const current = readCompleted();
  const next = current.includes(slug) ? current : [...current, slug];
  memory = next;
  try {
    window.localStorage.setItem(LEARN_PROGRESS_KEY, JSON.stringify(next));
  } catch (error) {
    console.warn("[tiger-tla learn] chapter PASS kept for this visit only (localStorage unavailable):", error);
  }
  return next;
};
