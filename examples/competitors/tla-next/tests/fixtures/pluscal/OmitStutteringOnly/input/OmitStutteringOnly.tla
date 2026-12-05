---- MODULE OmitStutteringOnly ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm OmitStutteringOnly {
  variables x = 0;
  process (Forever = 0) {
    f: while (TRUE) { x := 1 - x }
  }
  process (Once \in 1..2) {
    o: x := 0
  }
}
*)

====
