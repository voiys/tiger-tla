/**
 * Pure spring physics stepper for interactive physical toys (Hero + Chapters 1–8).
 * Seeded by P-01 so P-02, P-03a, and P-03b compile in parallel; P-03a owns
 * src/pages/learn/engine/** and may extend this module without breaking these exports.
 */

export interface SpringValue {
  readonly pos: number;
  readonly vel: number;
  readonly target: number;
}

export const TIGER_SPRING = {
  stiffness: 220, // Crisp mechanical detent (no sluggish floatiness)
  damping: 24, // Slight authoritative settle, zero cartoon bounce
  restEps: 0.002,
} as const;

export const createSpring = (initial: number, target: number = initial): SpringValue => ({
  pos: initial,
  vel: 0,
  target,
});

export function stepSpring(s: SpringValue, deltaMs: number, reducedMotion: boolean): SpringValue {
  if (reducedMotion) return { pos: s.target, vel: 0, target: s.target };
  const dt = Math.min(Math.max(deltaMs, 0), 32) / 1000; // Clamp background-tab spikes
  const force = -TIGER_SPRING.stiffness * (s.pos - s.target) - TIGER_SPRING.damping * s.vel;
  const vel = s.vel + force * dt;
  const pos = s.pos + vel * dt;
  if (Math.abs(pos - s.target) < TIGER_SPRING.restEps && Math.abs(vel) < TIGER_SPRING.restEps) {
    return { pos: s.target, vel: 0, target: s.target };
  }
  return { pos, vel, target: s.target };
}

export const isSpringSettled = (s: SpringValue): boolean =>
  Math.abs(s.pos - s.target) < TIGER_SPRING.restEps && Math.abs(s.vel) < TIGER_SPRING.restEps;
