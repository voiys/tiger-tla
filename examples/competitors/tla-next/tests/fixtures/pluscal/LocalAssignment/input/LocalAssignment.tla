---- MODULE LocalAssignment ----
EXTENDS Naturals, TLC
(* --algorithm LocalAssignment {
  variables result = 0;
  process (Workers \in 1..2)
    variables r = [first |-> 0, second |-> 0], n = 0;
  {
    update: r.first := self || r.second := n;
            n := r.first + r.second;
            result := n;
    check: assert n = r.first + r.second
  }
} *)
====
