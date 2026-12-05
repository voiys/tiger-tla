---- MODULE FairAlgorithmMultiprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm FairAlgorithmMultiprocess {
  variables n = 0;
  process (P \in 1..2) {
    p1: n := n + 1;
    p2: skip
  }
  process (Q = 3) {
    q1: await n = 2
  }
}
*)

====
