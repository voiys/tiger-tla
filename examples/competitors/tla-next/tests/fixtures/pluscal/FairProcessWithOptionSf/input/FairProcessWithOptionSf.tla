---- MODULE FairProcessWithOptionSf ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcessWithOptionSf {
  variables n = 0;
  fair process (P \in 1..2) { p1: n := n + 1; p2:- skip }
  process (Q = 3) { q1: await n = 2 }
}
*)

====
