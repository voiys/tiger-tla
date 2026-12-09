/**
 * Learn chapters 1–4 (P-03a). The Edge Worker reaches this module through
 * LEARN_CHAPTERS (llms.txt, /learn/*.md, sitemap, OG cards), so module scope
 * stays DOM-free and side-effect free: every toy creates its DOM inside
 * `mountToy` only.
 */
import type { LearnChapterDef } from "../../../contracts.ts";
import { CHAPTER_01 } from "./ch01.ts";
import { CHAPTER_02 } from "./ch02.ts";
import { CHAPTER_03 } from "./ch03.ts";
import { CHAPTER_04 } from "./ch04.ts";

export const CHAPTERS_PART1: ReadonlyArray<LearnChapterDef> = [CHAPTER_01, CHAPTER_02, CHAPTER_03, CHAPTER_04];
