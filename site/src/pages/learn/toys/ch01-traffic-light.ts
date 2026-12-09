/**
 * Chapter 1 toy: Traffic Light Signal. A 3-lens housing (active lens springs
 * 1.0 -> 1.06 with a glow halo, inactive lenses dim to 0.22), a brass needle
 * on a cycle dial (green 0°, yellow 120°, red 240°, always rotating forward)
 * and a "Tick signal" lever that fires Next. Lenses the checker never reaches
 * are tagged UNREACHABLE; the tag column (x 146–214) and the dial (x 240–328)
 * never overlap. DOM is created only inside mountTrafficLightToy.
 */
import type { ToyController, ToyMountContext } from "../../../contracts.ts";
import { createSpringSet, svg } from "../engine/motion.ts";
import { parseStateText, unquote } from "../engine/spec.ts";
import { createToyFrame } from "../engine/toyFrame.ts";
import { toyValues } from "../engine/toyKit.ts";

const LENSES = [
  { color: "red", y: 48, angle: 240 },
  { color: "yellow", y: 118, angle: 120 },
  { color: "green", y: 188, angle: 0 },
] as const;

export const mountTrafficLightToy = (host: HTMLElement, initial: ToyMountContext): ToyController => {
  let ctx = initial;
  let unwrappedAngle = 0;
  const frame = createToyFrame(host, ctx, { title: "Traffic Light Signal", viewBox: "0 0 340 240", stageLabel: "Traffic light with three lenses and a cycle dial", readoutVars: ["light"] });

  const housing = svg("rect", { class: "toy-housing", x: 40, y: 12, width: 96, height: 214, rx: 14 });
  const lensEls = LENSES.map((lens) => {
    const glow = svg("circle", { class: `toy-lens-glow toy-lens-${lens.color}`, cx: 88, cy: lens.y, r: 38 });
    const disc = svg("circle", { class: `toy-lens toy-lens-${lens.color}`, cx: 0, cy: 0, r: 26 });
    const discGroup = svg("g", { transform: `translate(88 ${lens.y})` }, disc);
    const tag = svg("text", { class: "toy-tag", x: 146, y: lens.y + 4 }, "UNREACHABLE");
    frame.stage.append(glow, discGroup);
    frame.stage.append(tag);
    return { ...lens, glow, discGroup, tag };
  });
  frame.stage.prepend(housing);

  // Cycle dial
  const dialCx = 284;
  const dialCy = 120;
  const dial = svg("g", { class: "toy-dial" }, svg("circle", { class: "toy-dial-face", cx: dialCx, cy: dialCy, r: 44 }));
  for (const lens of LENSES) {
    const rad = ((lens.angle - 90) * Math.PI) / 180;
    dial.append(svg("circle", { class: `toy-dial-pip toy-lens-${lens.color}`, cx: dialCx + Math.cos(rad) * 34, cy: dialCy + Math.sin(rad) * 34, r: 5 }));
  }
  const needle = svg("line", { class: "toy-needle", x1: 0, y1: 6, x2: 0, y2: -30 });
  const needleGroup = svg("g", { transform: `translate(${dialCx} ${dialCy})` }, needle, svg("circle", { class: "toy-needle-hub", r: 5 }));
  dial.append(needleGroup);
  frame.stage.append(dial);

  frame.button("Next", "Tick signal");
  frame.button("Init", "Reset");

  const springs = createSpringSet((get) => {
    for (const lens of lensEls) {
      const on = get(`on:${lens.color}`);
      lens.discGroup.setAttribute("transform", `translate(88 ${lens.y}) scale(${1 + 0.06 * on})`);
      lens.discGroup.style.opacity = String(0.22 + 0.78 * on);
      lens.glow.style.opacity = String(on * 0.9);
    }
    needleGroup.setAttribute("transform", `translate(${dialCx} ${dialCy}) rotate(${get("angle")})`);
  });

  const render = (): void => {
    frame.sync(ctx);
    const light = unquote(toyValues(ctx).light);
    const reachable = new Set((ctx.wasmResult?.states_text ?? []).map((text) => unquote(parseStateText(text).light)));
    for (const lens of lensEls) {
      springs.set(`on:${lens.color}`, lens.color === light ? 1 : 0);
      lens.tag.style.display = ctx.wasmResult !== null && reachable.size > 0 && !reachable.has(lens.color) ? "" : "none";
    }
    const target = LENSES.find((lens) => lens.color === light)?.angle;
    if (target !== undefined) {
      const current = ((unwrappedAngle % 360) + 360) % 360;
      let delta = target - current;
      if (delta < 0) delta += 360;
      unwrappedAngle += delta;
      springs.set("angle", unwrappedAngle);
    }
  };

  springs.set("angle", 0, true);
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
