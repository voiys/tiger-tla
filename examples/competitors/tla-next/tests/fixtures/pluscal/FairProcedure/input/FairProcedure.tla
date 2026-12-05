---- MODULE FairProcedure ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcedure {
  variables z = 0;
  procedure Bump() {
    b1:  z := z + 1;
    b2:+ await z > 0;
    b3:- return
  }
  procedure Idle() {
    i1: skip;
        return
  }
  fair process (F \in 1..2) {
    f1: call Bump();
    f2: call Idle()
  }
  fair+ process (G = 3) {
    g1: call Bump()
  }
  process (H = 4) {
    h1: call Idle()
  }
}
*)

====
