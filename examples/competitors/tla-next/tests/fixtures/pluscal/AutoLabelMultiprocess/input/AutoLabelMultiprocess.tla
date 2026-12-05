---- MODULE AutoLabelMultiprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm AutoLabelMultiprocess {
  variables x = 0;
  process (P \in 1..2) {
    while (x < 2) { x := x + 1 };
    x := 5;
    either { x := 6 } or { x := 7; x := 8 }
  }
}
*)

====
