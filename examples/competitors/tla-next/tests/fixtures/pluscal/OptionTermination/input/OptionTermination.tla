---- MODULE OptionTermination ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm OptionTermination {
  variables n = 0;
  procedure Tick() { t: n := n + 1; return }
  process (P \in 1..2) { p1: call Tick(); p2: skip }
  process (Q = 3) { q1: await n = 2 }
}
*)

====
