---- MODULE FairLabelModifiers ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairLabelModifiers {
  variables v = 0;
  fair process (W \in 1..2) {
    a:  v := v + 1;
    b:+ await v > 1;
    c:- v := 0;
    d:  skip
  }
  fair+ process (S = 3) {
    e:  v := v + 1;
    f:- v := v + 1;
    g:+ skip
  }
}
*)

====
