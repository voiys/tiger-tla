/**
 * DOM-free curriculum catalog consumed by both the Cloudflare Worker (seo.ts,
 * markdown.ts, og.ts, agent/index.ts) and the client Learn page.
 *
 * IMPORTANT: Never import Foldkit UI, DOM APIs, or CSS here, nor in part1.ts or
 * part2.ts — Cloudflare workerd evaluates this module directly at the edge.
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { CHAPTERS_PART1 } from "./part1.ts";
import { CHAPTERS_PART2 } from "./part2.ts";

export const LEARN_CHAPTERS: ReadonlyArray<LearnChapterDef> = [...CHAPTERS_PART1, ...CHAPTERS_PART2];

export const findLearnChapter = (slug: string): LearnChapterDef | undefined =>
  LEARN_CHAPTERS.find((chapter) => chapter.slug === slug);
