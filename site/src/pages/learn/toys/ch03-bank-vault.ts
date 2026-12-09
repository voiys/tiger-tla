/**
 * Chapter 3 toy: Bank Vault Transfer. Two brass-trimmed ledgers (Checking,
 * Savings) whose coin stacks spring via scaleY, an armored transit pipe that
 * carries the $40 in flight, and an Auditor bar re-checking
 * checking + savings = 100 after every step (red with "60 + 0 = 60 ≠ 100"
 * when TotalConserved breaks). The SVG bar only holds the short sum (at most
 * "100 + 100 = 200 ≠ 100"); the sentence naming the rule lives in the HTML
 * status line under the stage. Action buttons follow the spec on screen, so
 * the fixed spec shows TransferToSavings instead of Debit/Credit.
 * DOM is created only inside mountBankVaultToy.
 */
import type { ToyController, ToyMountContext } from "../../../contracts.ts";
import { createSpringSet, svg } from "../engine/motion.ts";
import { createToyFrame } from "../engine/toyFrame.ts";
import { intValue, toyValues } from "../engine/toyKit.ts";

const BAR_H = 120;
const BAR_BOTTOM = 160;

const LABELS: Readonly<Record<string, string>> = {
  DebitChecking: "Debit checking",
  CreditSavings: "Credit savings",
  TransferToSavings: "Transfer → savings",
  TransferBack: "Transfer back",
};

export const mountBankVaultToy = (host: HTMLElement, initial: ToyMountContext): ToyController => {
  let ctx = initial;
  let renderedActions = "";
  const frame = createToyFrame(host, ctx, {
    title: "Bank Vault Transfer",
    viewBox: "0 0 320 230",
    stageLabel: "Two vault ledgers joined by a transit pipe, watched by an auditor",
    readoutVars: ["checking", "savings", "inFlight"],
  });

  const vault = (x: number, name: string) => {
    frame.stage.append(svg("rect", { class: "toy-vault", x: x - 4, y: BAR_BOTTOM - BAR_H - 4, width: 68, height: BAR_H + 8, rx: 4 }));
    const fill = svg("rect", { class: "toy-coins", x, y: BAR_BOTTOM - BAR_H, width: 60, height: BAR_H });
    const amount = svg("text", { class: "toy-amount", x: x + 30, y: BAR_BOTTOM + 20, "text-anchor": "middle" }, "$0");
    frame.stage.append(fill, amount, svg("text", { class: "toy-caption", x: x + 30, y: BAR_BOTTOM - BAR_H - 12, "text-anchor": "middle" }, name));
    return { fill, amount, x };
  };
  const checking = vault(24, "checking");
  const savings = vault(236, "savings");

  frame.stage.append(svg("rect", { class: "toy-pipe", x: 92, y: 92, width: 136, height: 20, rx: 10 }));
  const coin = svg("g", { class: "toy-coin" }, svg("circle", { r: 15 }), svg("text", { y: 4, "text-anchor": "middle" }, "$40"));
  frame.stage.append(coin, svg("text", { class: "toy-caption", x: 160, y: 132, "text-anchor": "middle" }, "inFlight"));

  const auditBar = svg("rect", { class: "toy-audit", x: 16, y: 196, width: 288, height: 26, rx: 3 });
  const auditText = svg("text", { class: "toy-audit-text", x: 160, y: 213, "text-anchor": "middle" }, "checking + savings = 100");
  frame.stage.append(auditBar, auditText);

  const actionGroup = frame.group("Bank");
  const resetGroup = frame.group("Vault");
  frame.button("Init", "Reset", resetGroup);

  const springs = createSpringSet((get) => {
    for (const [key, vaultEl] of [["checking", checking], ["savings", savings]] as const) {
      const ratio = Math.max(0, Math.min(1.2, get(key) / 100));
      vaultEl.fill.setAttribute("transform", `translate(0 ${BAR_BOTTOM}) scale(1 ${ratio}) translate(0 ${-BAR_BOTTOM})`);
    }
    const flight = get("flight");
    coin.setAttribute("transform", `translate(${92 + 20 + flight * 120} 102) scale(${0.4 + 0.6 * get("coin")})`);
    coin.style.opacity = String(get("coin"));
  });

  const render = (): void => {
    // Buttons mirror the actions of the spec currently on screen (starter vs fixed).
    const actions = ctx.spec.lines.filter((line) => line.role === "action_header" && line.actionTag !== undefined).map((line) => line.actionTag ?? "");
    const key = actions.join(",");
    if (key !== renderedActions) {
      renderedActions = key;
      actionGroup.querySelectorAll("button").forEach((btn) => btn.remove());
      for (const action of actions) frame.button(action, LABELS[action] ?? action, actionGroup);
    }
    frame.sync(ctx);
    const values = toyValues(ctx);
    const c = intValue(values, "checking");
    const s = intValue(values, "savings");
    const f = intValue(values, "inFlight");
    const ready = !Number.isNaN(c) && !Number.isNaN(s);
    springs.set("checking", ready ? c : 100);
    springs.set("savings", ready ? s : 0);
    springs.set("coin", f > 0 ? 1 : 0);
    springs.set("flight", f > 0 ? 0.5 : s > 0 && !Number.isNaN(s) ? 1 : 0);
    checking.amount.textContent = ready ? `$${c}` : "$100";
    savings.amount.textContent = ready ? `$${s}` : "$0";
    const total = c + s;
    const ok = !ready || total === 100;
    auditBar.dataset.tone = ready ? (ok ? "ok" : "bad") : "idle";
    auditText.textContent = ready ? (ok ? `${c} + ${s} = 100` : `${c} + ${s} = ${total} ≠ 100`) : "checking + savings = 100";
    frame.status.hidden = !ready;
    frame.status.dataset.tone = ok ? "ok" : "bad";
    frame.status.textContent = !ready
      ? ""
      : ok
        ? "Auditor: checking + savings = 100. TotalConserved holds."
        : `Auditor: checking + savings = ${total}, not 100. TotalConserved fails here.`;
  };

  springs.set("checking", 100, true);
  springs.set("savings", 0, true);
  springs.set("coin", 0, true);
  springs.set("flight", 0, true);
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
