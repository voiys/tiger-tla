---- MODULE DefineBlock ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm DefineBlock {
  variables x = 0, y = 0;
  define {
    Sum == x + y
    Small(v) == v < 3
  }
  process (P \in 1..2)
    variable mine = 0;
  {
    d1: while (Small(Sum)) { x := x + 1; mine := Sum };
    d2: y := mine
  }
}
*)

====
