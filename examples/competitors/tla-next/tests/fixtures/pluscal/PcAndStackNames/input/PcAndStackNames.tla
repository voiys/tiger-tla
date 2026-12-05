---- MODULE PcAndStackNames ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm PcAndStackNames {
  variables x = 0;
  procedure Q(p) variable l = p; { q1: x := l; return }
  process (A \in {1, 2}) variable l = 0; {
    a1: call Q(self);
    a2: l := x;
        if (l = 1) { goto Done } else { goto a1 }
  }
}
*)

====
