---- MODULE FairProcedureTransitive ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcedureTransitive {
  variables n = 0;
  procedure Leaf() { l1: n := n + 1; return }
  procedure Mid() { m1: call Leaf(); m2: return }
  procedure Unused() { u1: skip; return }
  fair process (P \in 1..2) { p1: call Mid() }
  fair+ process (Q = 3) { q1: call Leaf() }
  process (R = 4) { r1: call Unused() }
}
*)

====
