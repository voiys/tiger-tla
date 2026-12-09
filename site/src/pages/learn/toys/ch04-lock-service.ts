/**
 * Chapter 4 toy: Distributed Lock Service. Three client badges (c1, c2, c3)
 * around a central lock slot. The vermilion key flies on an (x, y) spring to
 * whichever client is `holder`; when the Grant bug lets two clients hold the
 * lock, a ghost key sparks on every extra holder. Each client has Request,
 * Grant and Release controls that fire the exact parameterized action
 * (`Grant("c2")`). DOM is created only inside mountLockServiceToy.
 */
import type { ToyController, ToyMountContext } from "../../../contracts.ts";
import { createSpringSet, svg } from "../engine/motion.ts";
import { createToyFrame } from "../engine/toyFrame.ts";
import { parseFunctionValue, toyValues, unquote } from "../engine/toyKit.ts";

const CLIENTS = [
  { id: "c1", x: 60, y: 60 },
  { id: "c2", x: 260, y: 60 },
  { id: "c3", x: 160, y: 196 },
] as const;
const CENTER = { x: 160, y: 104 };

/** A small line-drawn key (bow, shaft, two teeth), centred on 0,0. Replaces the tofu-prone ⚿ glyph. */
const keyGlyph = (scale: number): SVGGElement =>
  svg(
    "g",
    { class: "toy-key-glyph", transform: `scale(${scale})`, "aria-hidden": "true" },
    svg("circle", { cx: -3.6, cy: 0, r: 2.9 }),
    svg("path", { d: "M -0.7 0 H 6.4 M 4.4 0 V 3.2 M 6.4 0 V 2.4" }),
  );

export const mountLockServiceToy = (host: HTMLElement, initial: ToyMountContext): ToyController => {
  let ctx = initial;
  const frame = createToyFrame(host, ctx, {
    title: "Distributed Lock Service",
    viewBox: "0 0 320 240",
    stageLabel: "Lock server with three clients and one key",
    readoutVars: ["holder", "status"],
  });

  for (const client of CLIENTS) {
    frame.stage.append(svg("line", { class: "toy-wire", x1: CENTER.x, y1: CENTER.y, x2: client.x, y2: client.y }));
  }
  frame.stage.append(
    svg("circle", { class: "toy-lock-slot", cx: CENTER.x, cy: CENTER.y, r: 28 }),
    svg("text", { class: "toy-caption", x: CENTER.x, y: CENTER.y + 44, "text-anchor": "middle" }, "lock server"),
  );

  const badges = CLIENTS.map((client) => {
    const status = svg("text", { class: "toy-card-status", y: 14, "text-anchor": "middle" }, "idle");
    const ghost = svg("g", { class: "toy-ghost-key", transform: "translate(0 -34)" }, svg("circle", { r: 9 }), keyGlyph(0.75));
    const badge = svg(
      "g",
      { class: "toy-badge", transform: `translate(${client.x} ${client.y})` },
      svg("rect", { class: "toy-card-body", x: -36, y: -22, width: 72, height: 44, rx: 6 }),
      svg("text", { class: "toy-card-name", y: -4, "text-anchor": "middle" }, client.id),
      status,
      ghost,
    );
    frame.stage.append(badge);
    const group = frame.group(client.id);
    frame.button(`Request("${client.id}")`, "Request", group);
    frame.button(`Grant("${client.id}")`, "Grant", group);
    frame.button(`Release("${client.id}")`, "Release", group);
    return { ...client, badge, status, ghost };
  });
  frame.button("Init", "Reset", frame.group("server"));

  const key = svg("g", { class: "toy-key" }, svg("circle", { r: 12 }), keyGlyph(1));
  frame.stage.append(key);

  const springs = createSpringSet((get) => {
    key.setAttribute("transform", `translate(${get("kx")} ${get("ky")}) scale(${get("ks")})`);
    for (const badge of badges) {
      badge.ghost.style.opacity = String(get(`ghost:${badge.id}`));
      badge.ghost.setAttribute("transform", `translate(0 ${-34 - 6 * get(`ghost:${badge.id}`)})`);
    }
  });

  const render = (): void => {
    frame.sync(ctx);
    const values = toyValues(ctx);
    const status = parseFunctionValue(values.status);
    const holder = unquote(values.holder) || "none";
    const holding = CLIENTS.filter((client) => unquote(status[client.id]) === "holding").map((client) => client.id);
    for (const badge of badges) {
      const s = unquote(status[badge.id]) || "idle";
      badge.status.textContent = s;
      badge.badge.dataset.status = s;
      const isGhost = holding.length > 1 && s === "holding" && badge.id !== holder;
      springs.set(`ghost:${badge.id}`, isGhost ? 1 : 0);
    }
    const target = CLIENTS.find((client) => client.id === holder);
    springs.set("kx", target === undefined ? CENTER.x : target.x);
    springs.set("ky", target === undefined ? CENTER.y : target.y - 34);
    springs.set("ks", target === undefined ? 1 : 0.85);
    frame.root.dataset.conflict = holding.length > 1 ? "true" : "false";
  };

  springs.set("kx", CENTER.x, true);
  springs.set("ky", CENTER.y, true);
  springs.set("ks", 1, true);
  for (const client of CLIENTS) springs.set(`ghost:${client.id}`, 0, true);
  render();

  return {
    update: (next) => {
      ctx = { ...ctx, ...next };
      render();
    },
    destroy: () => {
      springs.destroy();
      frame.destroy();
    },
  };
};
