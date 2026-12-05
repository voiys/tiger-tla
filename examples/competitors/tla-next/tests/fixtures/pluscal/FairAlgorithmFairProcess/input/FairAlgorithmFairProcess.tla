---- MODULE FairAlgorithmFairProcess ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm FairAlgorithmFairProcess {
  variables n = 0;
  fair+ process (P \in 1..2) { p1: n := n + 1 }
  process (Q = 3) { q1: await n = 2 }
}
*)

====
