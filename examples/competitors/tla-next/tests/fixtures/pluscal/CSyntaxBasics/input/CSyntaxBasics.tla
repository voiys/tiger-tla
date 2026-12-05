---- MODULE CSyntaxBasics ----
EXTENDS Naturals, Sequences, TLC
CONSTANT N

(*
--algorithm CSyntaxBasics {
  variables x = 0, y \in 1..N, done = FALSE;
  {
    a: while (x < N) {
         if (y > x) { x := x + 1 }
         else if (y = x) { x := x + 2; }
         else { skip };
       };
    b: assert x >= N;
       print <<x, y>>;
       await ~done;
    c: if (x = N) { done := TRUE; goto e };
    d: x := 0;
    e: skip
  }
}
*)

====
