---- MODULE FairMinusLabelsMany ----
EXTENDS Naturals, Sequences, TLC
CONSTANT N

(*
--algorithm FairMinusLabelsMany {
  variables v = 0;
  fair process (W \in 1..2) {
    a:- v := v + 1;
    b:- v := v + 1;
    c:+ v := v + 1;
    d:+ skip
  }
  fair process (S = N + 1) {
    e:- v := v + 1;
    f:+ skip
  }
}
*)

====
