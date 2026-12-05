---- MODULE MacroC ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm MacroC {
  variables sem = 1, owner = [i \in 1..2 |-> FALSE];
  macro P(s) { await s > 0; s := s - 1 }
  macro V(s) { s := s + 1 }
  macro Mark(i, val) {
    if (val) { owner[i] := TRUE } else { owner[i] := FALSE }
  }
  process (Proc \in 1..2) {
    enter: P(sem);
           Mark(self, TRUE);
    exit:  Mark(self, FALSE);
           V(sem)
  }
}
*)

====
