---- MODULE OmitPcMultiprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--fair algorithm OmitPcMultiprocess {
  variables x = 0;
  fair process (Up \in 1..2) {
    u: while (TRUE) { await x < 3; x := x + 1 }
  }
  process (Down = 0) {
    d: while (TRUE) { await x > 0; x := x - 1 }
  }
}
*)

====
