---- MODULE CSyntaxAssign ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm CSyntaxAssign {
  variables f = [i \in 1..3 |-> 0], r = [a |-> 0, b |-> <<1, 2>>], x = 1, y = 2;
  {
    s: x := y || y := x;
    t: f[1] := x || f[2] := y;
    u: r.a := f[1] || r.b[2] := 7;
       x := r.a;
    v: with (i \in 1..3) { f[i] := f[i] + 1 }
  }
}
*)

====
