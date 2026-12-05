---- MODULE ErrorMissingLabel ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ErrorMissingLabel {
  variables x = 0;
  process (P \in 1..2) {
    p1: x := 1;
        x := 2
  }
}
*)

====
