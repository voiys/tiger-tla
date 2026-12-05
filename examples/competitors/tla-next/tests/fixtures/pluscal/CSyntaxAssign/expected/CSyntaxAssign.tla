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
\* BEGIN TRANSLATION (chksum(pcal) = "1aa7d286" /\ chksum(tla) = "18096e4f")
VARIABLES pc, f, r, x, y

vars == << pc, f, r, x, y >>

Init == (* Global variables *)
        /\ f = [i \in 1..3 |-> 0]
        /\ r = [a |-> 0, b |-> <<1, 2>>]
        /\ x = 1
        /\ y = 2
        /\ pc = "s"

s == /\ pc = "s"
     /\ /\ x' = y
        /\ y' = x
     /\ pc' = "t"
     /\ UNCHANGED << f, r >>

t == /\ pc = "t"
     /\ f' = [f EXCEPT ![1] = x,
                       ![2] = y]
     /\ pc' = "u"
     /\ UNCHANGED << r, x, y >>

u == /\ pc = "u"
     /\ r' = [r EXCEPT !.a = f[1],
                       !.b[2] = 7]
     /\ x' = r'.a
     /\ pc' = "v"
     /\ UNCHANGED << f, y >>

v == /\ pc = "v"
     /\ \E i \in 1..3:
          f' = [f EXCEPT ![i] = f[i] + 1]
     /\ pc' = "Done"
     /\ UNCHANGED << r, x, y >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == s \/ t \/ u \/ v
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
