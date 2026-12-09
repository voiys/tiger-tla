/**
 * /learn (syllabus hub) and /learn/:slug (chapter studio), owned by P-03a.
 *
 * Exports (DESIGN_SPEC §3.1):
 *   - `learnPage: PageView` (id "learn"), mounted by src/router.ts
 *   - `LEARN_CHAPTERS`, re-exported from `./chapters/index.ts` (the Edge Worker
 *     imports that module directly, so this client module may import CSS/UI)
 *
 * `mount` builds a private Foldkit `Runtime.makeElement` on its container and
 * starts it with `Runtime.embed`. Chapter switches (/learn -> /learn/03-...)
 * arrive through `updateRoute` -> inbound `route` Port, so the page is never
 * re-mounted. Titles are set by the SetTitle Command (setPageTitle +
 * SITE_TITLES), never by writing document.title.
 *
 * TEA owns the route, the syllabus, the narrative and the prediction quiz.
 * The interactive parts (toy, bilingual spec, state graph, editor, WASM
 * checks) live in one imperative `LearnStudio` per chapter visit, attached
 * through two keyed `Mount`s (left pane toy, right pane bench). The studio
 * reports challenge PASSes back through the inbound `progress` Port.
 * Every DOM query is scoped to `.learn-root`.
 */
import "../../components/BilingualSpec.css";
import "./engine/learn.css";

import * as Effect from "effect/Effect";
import * as Schema from "effect/Schema";
import { Command, Mount, Port, Runtime, Subscription, type Update } from "foldkit";
import type { Html, HtmlBuilder } from "foldkit/html";
import { defineMessageUnion } from "foldkit/message";
import { modifyFields } from "foldkit/struct";

import {
  LEARN_CHAPTER_SLUGS,
  SITE_TITLES,
  fallbackTitleForRoute,
  setPageTitle,
  type LearnChapterDef,
  type PageView,
  type SiteRoute,
} from "../../contracts.ts";
import { LEARN_CHAPTERS } from "./chapters/index.ts";
import { layoutDag } from "./engine/dag.ts";
import { markCompleted, readCompleted } from "./engine/progress.ts";
import { LearnStudio } from "./engine/studio.ts";

export { LEARN_CHAPTERS };

// ============================================================================
// Helpers
// ============================================================================

const MINUTES = new Intl.NumberFormat("en-US");

const chapterSlugOf = (route: SiteRoute): string | null => (route._tag === "LearnChapter" ? route.slug : null);
const findChapter = (slug: string): LearnChapterDef | undefined => LEARN_CHAPTERS.find((chapter) => chapter.slug === slug);
const pad2 = (value: number): string => (value < 10 ? `0${value}` : String(value));
const humanize = (slug: string): string => {
  const text = slug.replace(/^\d+-/, "").replace(/-/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
};
const titleOfSlug = (slug: string): string => findChapter(slug)?.title ?? humanize(slug);

/** Same string the Edge puts in <title> for this URL (SITE_TITLES, contracts.ts §11). */
const titleFor = (slug: string | null): string => {
  if (slug === null) return SITE_TITLES.learnIndex;
  const chapter = findChapter(slug);
  return chapter === undefined ? fallbackTitleForRoute({ _tag: "LearnChapter", slug }) : SITE_TITLES.chapter(chapter.title);
};

// ============================================================================
// Model / Message
// ============================================================================

const Pick = Schema.Struct({ slug: Schema.String, option: Schema.String });

const Model = Schema.Struct({
  slug: Schema.NullOr(Schema.String),
  completed: Schema.Array(Schema.String),
  picks: Schema.Array(Pick),
});
type Model = typeof Model.Type;

const Message = defineMessageUnion({
  ChangedRoute: { slug: Schema.NullOr(Schema.String) },
  ChangedProgress: { completed: Schema.Array(Schema.String) },
  PickedPrediction: { slug: Schema.String, option: Schema.String },
  ClickedRetryPrediction: { slug: Schema.String },
  CompletedSetTitle: {},
  MountedStudioPart: {},
});
type Message = typeof Message.Type;

const SetTitle = Command.define("SetTitle", {
  args: { title: Schema.String },
  messages: [Message.CompletedSetTitle],
  execute: ({ title }) =>
    Effect.sync(() => {
      setPageTitle(title);
      return Message.CompletedSetTitle();
    }),
});

const ports = {
  inbound: {
    route: Port.inbound(Schema.Struct({ slug: Schema.NullOr(Schema.String) })),
    progress: Port.inbound(Schema.Struct({ completed: Schema.Array(Schema.String) })),
  },
  outbound: {},
};

const update = (model: Model, message: Message): Update.Return<Model, Message> =>
  Message.match<Update.Return<Model, Message>>(message, {
    ChangedRoute: ({ slug }) =>
      slug === model.slug
        ? { model }
        : { model: modifyFields(model, { slug: () => slug }), commands: [SetTitle({ title: titleFor(slug) })] },
    ChangedProgress: ({ completed }) => ({ model: modifyFields(model, { completed: () => completed }) }),
    PickedPrediction: ({ slug, option }) => ({
      model: modifyFields(model, { picks: (picks) => [...picks.filter((pick) => pick.slug !== slug), { slug, option }] }),
    }),
    ClickedRetryPrediction: ({ slug }) => ({
      model: modifyFields(model, { picks: (picks) => picks.filter((pick) => pick.slug !== slug) }),
    }),
    CompletedSetTitle: () => ({ model }),
    MountedStudioPart: () => ({ model }),
  });

const subscriptions = Subscription.make<Model, Message>()(() => ({
  route: Port.subscriptionEntry(ports.inbound.route, ({ slug }) => Message.ChangedRoute({ slug })),
  progress: Port.subscriptionEntry(ports.inbound.progress, ({ completed }) => Message.ChangedProgress({ completed })),
}));

// ============================================================================
// Views
// ============================================================================

type MountFactory = (slug: string) => Parameters<HtmlBuilder<Message>["OnMount"]>[0];

interface ViewDeps {
  readonly toyMount: MountFactory;
  readonly benchMount: MountFactory;
}

const passBadge = (h: HtmlBuilder<Message>, passed: boolean): Html =>
  passed ? h.span([h.Class("learn-pass-badge"), h.AriaLabel("Challenge passed")], ["Passed"]) : h.empty;

/** New syntax as one quiet typographic line: `New: VARIABLES, Init, Next` (no boxed pills). */
const conceptsLine = (h: HtmlBuilder<Message>, label: string, concepts: ReadonlyArray<string>): Html =>
  h.p(
    [h.Class("learn-concepts")],
    [h.span([h.Class("learn-concepts-label")], [`${label} `]), ...concepts.flatMap((concept, index) => (index === 0 ? [h.code([], [concept])] : [", ", h.code([], [concept])]))],
  );

const syllabusView = (model: Model, h: HtmlBuilder<Message>): Html => {
  const layout = layoutDag(LEARN_CHAPTERS.map((chapter) => ({ slug: chapter.slug, index: chapter.index, prerequisites: chapter.prerequisites })));
  const perColumn = new Map<number, number>();
  for (const node of layout.nodes) perColumn.set(node.column, (perColumn.get(node.column) ?? 0) + 1);
  const position = (slug: string): { readonly x: number; readonly y: number } => {
    const node = layout.nodes.find((entry) => entry.slug === slug);
    if (node === undefined) return { x: 0, y: 0 };
    const count = perColumn.get(node.column) ?? 1;
    return { x: ((node.column + 0.5) / Math.max(1, layout.columns)) * 100, y: ((node.row + 0.5) / count) * 100 };
  };
  const totalMinutes = LEARN_CHAPTERS.reduce((sum, chapter) => sum + chapter.estimatedMinutes, 0);
  const passedCount = LEARN_CHAPTERS.filter((chapter) => model.completed.includes(chapter.slug)).length;
  const missing = LEARN_CHAPTER_SLUGS.filter((slug) => findChapter(slug) === undefined);

  return h.section(
    [h.Class("learn-root learn-syllabus")],
    [
      h.div(
        [h.Class("learn-stage")],
        [
          h.header(
            [h.Class("learn-hero")],
            [
              h.h1([h.Class("learn-hero-title")], ["Learn TLA+ on eight broken systems."]),
              h.p(
                [h.Class("learn-hero-lead")],
                [
                  "A traffic light, a ticket counter, a bank vault, two-phase commit. Each one has a bug. Find it by hand, then let the checker try every ordering and fix the spec. Every line reads as TLA+ or plain English.",
                ],
              ),
              h.p(
                [h.Class("learn-hero-meta")],
                [
                  `${LEARN_CHAPTERS.length} chapters · about ${MINUTES.format(totalMinutes)} min`,
                  // Progress is earned state: say nothing until a challenge has passed.
                  passedCount > 0 ? ` · ${passedCount} of ${LEARN_CHAPTERS.length} passed` : "",
                ],
              ),
            ],
          ),
          h.section(
            [h.Class("learn-dag-wrap surface-figure"), h.AriaLabel("Concept dependency graph")],
            [
              h.div(
                [h.Class("learn-dag"), h.Style({ "--dag-columns": String(Math.max(1, layout.columns)), "--dag-rows": String(Math.max(1, layout.rows)) })],
                [
                  h.svg(
                    [h.Class("learn-dag-edges"), h.ViewBox("0 0 100 100"), h.PreserveAspectRatio("none"), h.AriaHidden(true)],
                    layout.edges.map((edge) => {
                      const a = position(edge.from);
                      const b = position(edge.to);
                      const mid = (a.x + b.x) / 2;
                      return h.path([h.Class("learn-dag-edge"), h.D(`M ${a.x} ${a.y} C ${mid} ${a.y}, ${mid} ${b.y}, ${b.x} ${b.y}`), h.VectorEffect("non-scaling-stroke")], []);
                    }),
                  ),
                  ...LEARN_CHAPTERS.map((chapter) => {
                    const p = position(chapter.slug);
                    const passed = model.completed.includes(chapter.slug);
                    return h.a(
                      [
                        h.Class("learn-dag-node"),
                        h.Href(`/learn/${chapter.slug}`),
                        h.DataAttribute("passed", passed ? "true" : "false"),
                        h.Style({ left: `${p.x}%`, top: `${p.y}%` }),
                      ],
                      [
                        h.span([h.Class("learn-dag-num")], [`Chapter ${chapter.index}`]),
                        h.span([h.Class("learn-dag-title")], [chapter.title]),
                        h.span([h.Class("learn-dag-meta")], [h.span([], [`${chapter.estimatedMinutes} min`]), passBadge(h, passed)]),
                      ],
                    );
                  }),
                ],
              ),
            ],
          ),
        ],
      ),
      h.ol(
        [h.Class("learn-cards")],
        LEARN_CHAPTERS.map((chapter) => {
          const passed = model.completed.includes(chapter.slug);
          return h.li(
            [h.Class("learn-card"), h.DataAttribute("passed", passed ? "true" : "false")],
            [
              h.p([h.Class("learn-card-meta")], [`Chapter ${chapter.index} · ${chapter.estimatedMinutes} min`, passed ? " · " : "", passBadge(h, passed)]),
              h.h2([h.Class("learn-card-title")], [h.a([h.Href(`/learn/${chapter.slug}`)], [chapter.title])]),
              h.p([h.Class("learn-card-sub")], [chapter.subtitle]),
              conceptsLine(h, "New:", chapter.conceptsIntroduced),
            ],
          );
        }),
      ),
      missing.length === 0
        ? h.empty
        : h.p([h.Class("learn-missing"), h.Role("status")], [`Still being written: ${missing.map((slug) => `chapter ${Number.parseInt(slug, 10)}, ${humanize(slug)}`).join("; ")}.`]),
    ],
  );
};

const railView = (model: Model, current: string, h: HtmlBuilder<Message>): Html => {
  const index = LEARN_CHAPTER_SLUGS.indexOf(current as (typeof LEARN_CHAPTER_SLUGS)[number]);
  const prev = index > 0 ? LEARN_CHAPTER_SLUGS[index - 1] : undefined;
  const next = index >= 0 && index < LEARN_CHAPTER_SLUGS.length - 1 ? LEARN_CHAPTER_SLUGS[index + 1] : undefined;
  return h.nav(
    [h.Class("learn-rail"), h.AriaLabel("Chapters")],
    [
      h.a([h.Class("learn-rail-home"), h.Href("/learn")], ["All chapters"]),
      h.ol(
        [h.Class("learn-rail-list")],
        LEARN_CHAPTER_SLUGS.map((slug, position) =>
          h.li(
            [],
            [
              h.a(
                [
                  h.Class("learn-rail-step"),
                  h.Href(`/learn/${slug}`),
                  h.Title(`${pad2(position + 1)} ${titleOfSlug(slug)}`),
                  h.AriaLabel(`Chapter ${position + 1}: ${titleOfSlug(slug)}${model.completed.includes(slug) ? " (passed)" : ""}`),
                  h.DataAttribute("passed", model.completed.includes(slug) ? "true" : "false"),
                  h.DataAttribute("available", findChapter(slug) === undefined ? "false" : "true"),
                  ...(slug === current ? [h.AriaCurrent("page")] : []),
                ],
                [pad2(position + 1)],
              ),
            ],
          ),
        ),
      ),
      h.div(
        [h.Class("learn-rail-nav")],
        [
          prev === undefined ? h.span([h.Class("learn-btn learn-btn-small"), h.AriaDisabled(true)], ["← Prev"]) : h.a([h.Class("learn-btn learn-btn-small"), h.Href(`/learn/${prev}`), h.AriaLabel(`Previous: ${titleOfSlug(prev)}`)], ["← Prev"]),
          next === undefined ? h.span([h.Class("learn-btn learn-btn-small"), h.AriaDisabled(true)], ["Next →"]) : h.a([h.Class("learn-btn learn-btn-small"), h.Href(`/learn/${next}`), h.AriaLabel(`Next: ${titleOfSlug(next)}`)], ["Next →"]),
        ],
      ),
    ],
  );
};

const predictionView = (model: Model, chapter: LearnChapterDef, h: HtmlBuilder<Message>): Html => {
  const pick = model.picks.find((entry) => entry.slug === chapter.slug)?.option;
  const chosen = chapter.prediction.options.find((option) => option.id === pick);
  return h.section(
    [h.Class("learn-predict"), h.AriaLabel("Prediction checkpoint"), h.DataAttribute("answered", chosen === undefined ? "false" : chosen.correct ? "correct" : "wrong")],
    [
      h.h2([h.Class("learn-predict-title")], ["Predict first"]),
      h.p([h.Class("learn-predict-prompt")], [chapter.prediction.prompt]),
      h.div(
        [h.Class("learn-predict-options"), h.Role("group"), h.AriaLabel("Your prediction")],
        chapter.prediction.options.map((option) =>
          h.button(
            [
              h.Type("button"),
              h.Class("learn-predict-option"),
              h.DataAttribute("state", pick === undefined ? "open" : option.id === pick ? (option.correct ? "correct" : "wrong") : option.correct ? "answer" : "idle"),
              h.AriaPressed(option.id === pick ? "true" : "false"),
              h.Disabled(pick !== undefined),
              h.OnClick(Message.PickedPrediction({ slug: chapter.slug, option: option.id })),
            ],
            [option.label],
          ),
        ),
      ),
      chosen === undefined ? h.p([h.Class("learn-predict-help")], ["Pick an answer, then replay it on the toy or the state graph."]) : h.empty,
      // Always mounted so screen readers announce the verdict when it appears.
      h.div(
        [h.Class("learn-predict-result"), h.Role("status"), h.DataAttribute("empty", chosen === undefined ? "true" : "false")],
        chosen === undefined
          ? []
          : [
              h.p([h.Class("learn-predict-verdict")], [chosen.correct ? "✓ " : "✗ ", chosen.explanation]),
              chosen.correct ? h.empty : h.button([h.Type("button"), h.Class("learn-btn learn-btn-small"), h.OnClick(Message.ClickedRetryPrediction({ slug: chapter.slug }))], ["Try again"]),
            ],
      ),
    ],
  );
};

const chapterView = (model: Model, slug: string, h: HtmlBuilder<Message>, deps: ViewDeps): Html => {
  const chapter = findChapter(slug);
  if (chapter === undefined) {
    return h.section(
      [h.Class("learn-root learn-chapter")],
      [
        railView(model, slug, h),
        h.div(
          [h.Class("learn-unavailable"), h.Role("status")],
          [
            h.p([h.Class("learn-chapter-meta")], [`Chapter ${Number.parseInt(slug, 10)}`]),
            h.h1([], [humanize(slug)]),
            h.p([], ["This chapter is still being written. Pick another one from the rail, or keep practising in the Playground."]),
            h.p([], [h.a([h.Class("learn-btn"), h.Href("/learn")], ["← All chapters"]), " ", h.a([h.Class("learn-btn"), h.Href("/playground")], ["Open Playground"])]),
          ],
        ),
      ],
    );
  }
  const passed = model.completed.includes(chapter.slug);
  return h.section(
    [h.Class("learn-root learn-chapter")],
    [
      railView(model, chapter.slug, h),
      h.header(
        [h.Class("learn-chapter-head")],
        [
          h.h1([h.Class("learn-chapter-title")], [chapter.title]),
          h.p([h.Class("learn-chapter-sub")], [chapter.subtitle]),
          h.p([h.Class("learn-chapter-meta")], [`Chapter ${chapter.index} of ${LEARN_CHAPTER_SLUGS.length} · ${chapter.estimatedMinutes} min · Toy: ${chapter.toyName}`, passed ? " · " : "", passBadge(h, passed)]),
          conceptsLine(h, "New in this chapter:", chapter.conceptsIntroduced),
        ],
      ),
      h.div(
        [h.Class("learn-split")],
        [
          h.div(
            [h.Class("learn-left")],
            [
              h.p([h.Class("learn-lead")], [chapter.directAnswerLead]),
              ...chapter.narrativeSections.map((section) =>
                h.section(
                  [h.Class("learn-section")],
                  [
                    h.h2([], [section.heading]),
                    ...section.paragraphs.map((paragraph) => h.p([], [paragraph])),
                    section.callout === undefined
                      ? h.empty
                      : h.aside([h.Class("learn-callout"), h.DataAttribute("kind", section.callout.kind)], [h.strong([], [section.callout.kind === "pitfall" ? "Pitfall" : section.callout.kind === "tip" ? "Tip" : "Note"]), " ", section.callout.text]),
                  ],
                ),
              ),
              predictionView(model, chapter, h),
              h.keyed("div")(`toy:${chapter.slug}`, [h.Class("learn-toy-host"), h.AriaLabel(chapter.toyName), h.OnMount(deps.toyMount(chapter.slug))], []),
            ],
          ),
          h.keyed("div")(`bench:${chapter.slug}`, [h.Class("learn-right"), h.OnMount(deps.benchMount(chapter.slug))], []),
        ],
      ),
    ],
  );
};

// ============================================================================
// Page
// ============================================================================

export const learnPage: PageView = {
  id: "learn",
  mount: (container, ctx) => {
    let sendProgress: ((completed: ReadonlyArray<string>) => void) | null = null;
    let disposed = false;
    const studios = new Map<string, { readonly studio: LearnStudio; refs: number }>();

    const acquire = (slug: string): LearnStudio | null => {
      const entry = studios.get(slug);
      if (entry !== undefined) {
        entry.refs += 1;
        return entry.studio;
      }
      const chapter = findChapter(slug);
      if (chapter === undefined || disposed) return null;
      const studio = new LearnStudio(chapter, ctx.wasm, {
        onPassed: (passedSlug) => {
          const completed = markCompleted(passedSlug);
          sendProgress?.(completed);
        },
        isPassed: (checkSlug) => readCompleted().includes(checkSlug),
      });
      studios.set(slug, { studio, refs: 1 });
      return studio;
    };

    const release = (slug: string): void => {
      const entry = studios.get(slug);
      if (entry === undefined) return;
      entry.refs -= 1;
      if (entry.refs <= 0) {
        studios.delete(slug);
        entry.studio.destroy();
      }
    };

    const MountToy = Mount.define("LearnMountToy", {
      args: { slug: Schema.String },
      messages: [Message.MountedStudioPart],
      execute: ({ element, slug }) =>
        Effect.gen(function* () {
          yield* Effect.acquireRelease(
            Effect.sync(() => {
              const studio = acquire(slug);
              if (element instanceof HTMLElement) studio?.attachToy(element);
              return studio;
            }),
            (studio) =>
              Effect.sync(() => {
                if (studio === null) return;
                studio.detachToy();
                release(slug);
              }),
          );
          return Message.MountedStudioPart();
        }),
    });

    const MountBench = Mount.define("LearnMountBench", {
      args: { slug: Schema.String },
      messages: [Message.MountedStudioPart],
      execute: ({ element, slug }) =>
        Effect.gen(function* () {
          yield* Effect.acquireRelease(
            Effect.sync(() => {
              const studio = acquire(slug);
              if (element instanceof HTMLElement) studio?.attachBench(element);
              return studio;
            }),
            (studio) =>
              Effect.sync(() => {
                if (studio === null) return;
                studio.detachBench();
                release(slug);
              }),
          );
          return Message.MountedStudioPart();
        }),
    });

    const deps: ViewDeps = {
      toyMount: (slug) => MountToy({ slug }),
      benchMount: (slug) => MountBench({ slug }),
    };

    const view = (model: Model, h: HtmlBuilder<Message>): Html =>
      model.slug === null ? syllabusView(model, h) : chapterView(model, model.slug, h, deps);

    const program = Runtime.makeElement({
      Model,
      init: () => {
        const slug = chapterSlugOf(ctx.route);
        return { model: { slug, completed: [...readCompleted()], picks: [] }, commands: [SetTitle({ title: titleFor(slug) })] };
      },
      update,
      view,
      subscriptions,
      ports,
      container,
    });
    const handle = Runtime.embed(program);
    sendProgress = (completed) => {
      if (!disposed) handle.ports.progress.send({ completed: [...completed] });
    };

    return {
      updateRoute: (route) => {
        handle.ports.route.send({ slug: chapterSlugOf(route) });
      },
      dispose: () => {
        if (disposed) return;
        disposed = true;
        handle.dispose();
        // Mount finalizers normally release the studios; tear down any that an async release left behind.
        for (const entry of studios.values()) entry.studio.destroy();
        studios.clear();
        // Release this page's wasm lease (never terminate the shared worker).
        ctx.wasm.dispose();
      },
    };
  },
};
