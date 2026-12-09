/**
 * Pure LastTicket semantics for the hero toy. Mirrors HERO_SPEC / HERO_FIXED_SPEC
 * exactly so the toy can only take steps the model allows; tiger-tla.wasm is
 * the authority on the verdict and the reachable graph.
 */
import type { HeroAction } from "./heroSpec.ts";

export type Buyer = "browsing" | "buying" | "done";

export interface TicketState {
  readonly tickets: number;
  readonly alice: Buyer;
  readonly bob: Buyer;
}

export const INITIAL_STATE: TicketState = { tickets: 1, alice: "browsing", bob: "browsing" };

export const stateKey = (state: TicketState): string => `${state.alice}|${state.bob}|${state.tickets}`;

export interface Blocked {
  readonly enabled: false;
  /** Plain-English guard that failed, phrased like the spec's English mode. */
  readonly reason: string;
}

export interface Enabled {
  readonly enabled: true;
  readonly next: TicketState;
  readonly changedVars: ReadonlyArray<string>;
}

export type StepResult = Blocked | Enabled;

const blocked = (reason: string): Blocked => ({ enabled: false, reason });

/** Fires `action` from `state`. `fixed` adds the `tickets > 0` guard to both buy steps. */
export const step = (state: TicketState, action: HeroAction, fixed: boolean): StepResult => {
  switch (action) {
    case "AliceChecks":
      if (state.alice !== "browsing") return blocked('only if alice is "browsing"');
      if (!(state.tickets > 0)) return blocked("only if tickets > 0");
      return { enabled: true, next: { ...state, alice: "buying" }, changedVars: ["alice"] };
    case "AliceBuys":
      if (state.alice !== "buying") return blocked('only if alice is "buying"');
      if (fixed && !(state.tickets > 0)) return blocked("only if tickets > 0");
      return { enabled: true, next: { ...state, tickets: state.tickets - 1, alice: "done" }, changedVars: ["tickets", "alice"] };
    case "BobChecks":
      if (state.bob !== "browsing") return blocked('only if bob is "browsing"');
      if (!(state.tickets > 0)) return blocked("only if tickets > 0");
      return { enabled: true, next: { ...state, bob: "buying" }, changedVars: ["bob"] };
    case "BobBuys":
      if (state.bob !== "buying") return blocked('only if bob is "buying"');
      if (fixed && !(state.tickets > 0)) return blocked("only if tickets > 0");
      return { enabled: true, next: { ...state, tickets: state.tickets - 1, bob: "done" }, changedVars: ["tickets", "bob"] };
  }
};

export const violatesNeverOversold = (state: TicketState): boolean => !(state.tickets >= 0);

/** Lane position target for a buyer's spring: browsing 0, buying 1, done 2. */
export const buyerStage = (buyer: Buyer): number => (buyer === "browsing" ? 0 : buyer === "buying" ? 1 : 2);

const BUYERS: ReadonlyArray<Buyer> = ["browsing", "buying", "done"];

export const isBuyer = (value: string): value is Buyer => (BUYERS as ReadonlyArray<string>).includes(value);
