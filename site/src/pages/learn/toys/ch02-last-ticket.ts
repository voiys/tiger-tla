/**
 * Chapter 2 toy: The Last Ticket. One golden ticket stub on the counter and
 * two buyer lanes (Alice, Bob). A buyer's card springs forward as its status
 * goes browsing -> buying -> done; when tickets drops below 0 the stub cracks
 * with an OVERSOLD stamp. "Replay race" fires the interleaving that breaks
 * NeverOversold step by step. Lane stops are 60 units apart so the BROWSING,
 * BUYING and DONE labels never touch. DOM is created only inside
 * mountLastTicketToy.
 */
import type { ToyController, ToyMountContext } from "../../../contracts.ts";
import { createSpringSet, prefersReducedMotion, svg } from "../engine/motion.ts";
import { createToyFrame } from "../engine/toyFrame.ts";
import { intValue, toyValues, unquote } from "../engine/toyKit.ts";

const STATUS_X: Readonly<Record<string, number>> = { browsing: 0, buying: 60, done: 120 };
const COUNTER_X = 274;
const STUB_X = COUNTER_X + 46;
const RACE = ["AliceChecks", "BobChecks", "AliceBuys", "BobBuys"] as const;
const RACE_STEP_MS = 650;

export const mountLastTicketToy = (host: HTMLElement, initial: ToyMountContext): ToyController => {
  let ctx = initial;
  const timers = new Set<ReturnType<typeof setTimeout>>();
  const frame = createToyFrame(host, ctx, {
    title: "The Last Ticket",
    viewBox: "0 0 380 210",
    stageLabel: "Ticket counter with one ticket and two buyer lanes",
    readoutVars: ["tickets", "alice", "bob"],
  });

  // Counter + ticket stub
  frame.stage.append(svg("rect", { class: "toy-counter", x: COUNTER_X, y: 20, width: 92, height: 170, rx: 6 }));
  const stubBody = svg("rect", { class: "toy-ticket", x: -34, y: -20, width: 68, height: 40, rx: 4 });
  const stubText = svg("text", { class: "toy-ticket-text", x: 0, y: 5, "text-anchor": "middle" }, "1");
  const crack = svg("path", { class: "toy-crack", d: "M -6 -20 L 4 -6 L -4 4 L 6 20" });
  const stub = svg("g", { transform: `translate(${STUB_X} 80)` }, stubBody, stubText, crack);
  const oversold = svg("text", { class: "toy-oversold", x: STUB_X, y: 150, "text-anchor": "middle" }, "OVERSOLD");
  frame.stage.append(stub, oversold, svg("text", { class: "toy-caption", x: STUB_X, y: 178, "text-anchor": "middle" }, "tickets"));

  // Buyer lanes
  const lanes = (["alice", "bob"] as const).map((name, index) => {
    const y = 40 + index * 92;
    frame.stage.append(svg("line", { class: "toy-lane", x1: 14, y1: y + 28, x2: 260, y2: y + 28 }));
    for (const [status, x] of Object.entries(STATUS_X)) {
      frame.stage.append(svg("text", { class: "toy-lane-label", x: 22 + x + 40, y: y + 46, "text-anchor": "middle" }, status));
    }
    const label = svg("text", { class: "toy-card-name", x: 40, y: 18, "text-anchor": "middle" }, name === "alice" ? "Alice" : "Bob");
    const status = svg("text", { class: "toy-card-status", x: 40, y: 34, "text-anchor": "middle" }, "browsing");
    const card = svg("g", { class: "toy-card", transform: `translate(22 ${y - 18})` }, svg("rect", { class: "toy-card-body", width: 80, height: 44, rx: 5 }), label, status);
    frame.stage.append(card);
    return { name, y, card, status };
  });

  const alice = frame.group("Alice");
  frame.button("AliceChecks", "Checks", alice);
  frame.button("AliceBuys", "Buys", alice);
  const bob = frame.group("Bob");
  frame.button("BobChecks", "Checks", bob);
  frame.button("BobBuys", "Buys", bob);
  const misc = frame.group("Counter");
  frame.button("Init", "Reset", misc);
  const replay = document.createElement("button");
  replay.type = "button";
  replay.className = "toy-btn toy-btn-accent";
  replay.textContent = "Replay race";
  misc.append(replay);

  const onReplay = (): void => {
    for (const timer of timers) clearTimeout(timer);
    timers.clear();
    ctx.onFireAction("Init");
    RACE.forEach((action, index) => {
      const timer = setTimeout(
        () => {
          timers.delete(timer);
          ctx.onFireAction(action);
        },
        (index + 1) * (prefersReducedMotion() ? 900 : RACE_STEP_MS),
      );
      timers.add(timer);
    });
  };
  replay.addEventListener("click", onReplay);

  const springs = createSpringSet((get) => {
    for (const lane of lanes) {
      lane.card.setAttribute("transform", `translate(${22 + get(`x:${lane.name}`)} ${lane.y - 18})`);
    }
    const crackAmount = get("crack");
    stub.setAttribute("transform", `translate(${STUB_X} 80) scale(${get("stub")}) rotate(${crackAmount * -6})`);
    crack.style.opacity = String(crackAmount);
    oversold.style.opacity = String(crackAmount);
  });

  const render = (): void => {
    frame.sync(ctx);
    const values = toyValues(ctx);
    const tickets = intValue(values, "tickets");
    stubText.textContent = Number.isNaN(tickets) ? "1" : String(tickets);
    for (const lane of lanes) {
      const status = unquote(values[lane.name]) || "browsing";
      lane.status.textContent = status;
      lane.card.dataset.status = status;
      springs.set(`x:${lane.name}`, STATUS_X[status] ?? 0);
    }
    springs.set("stub", tickets <= 0 ? 0.86 : 1);
    springs.set("crack", tickets < 0 ? 1 : 0);
    stub.dataset.state = tickets < 0 ? "oversold" : tickets === 0 ? "sold" : "available";
  };

  springs.set("crack", 0, true);
  springs.set("stub", 1, true);
  render();

  return {
    update: (next) => {
      ctx = { ...ctx, ...next };
      render();
    },
    destroy: () => {
      for (const timer of timers) clearTimeout(timer);
      timers.clear();
      replay.removeEventListener("click", onReplay);
      springs.destroy();
      frame.destroy();
    },
  };
};
