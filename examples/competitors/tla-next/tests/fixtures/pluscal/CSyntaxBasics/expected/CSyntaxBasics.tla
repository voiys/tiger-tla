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
\* BEGIN TRANSLATION (chksum(pcal) = "ff555673" /\ chksum(tla) = "5ee054b3")
VARIABLES pc, x, y, done

vars == << pc, x, y, done >>

Init == (* Global variables *)
        /\ x = 0
        /\ y \in 1..N
        /\ done = FALSE
        /\ pc = "a"

a == /\ pc = "a"
     /\ IF x < N
           THEN /\ IF y > x
                      THEN /\ x' = x + 1
                      ELSE /\ IF y = x
                                 THEN /\ x' = x + 2
                                 ELSE /\ TRUE
                                      /\ x' = x
                /\ pc' = "a"
           ELSE /\ pc' = "b"
                /\ x' = x
     /\ UNCHANGED << y, done >>

b == /\ pc = "b"
     /\ Assert(x >= N, "Failure of assertion at line 14, column 8.")
     /\ PrintT(<<x, y>>)
     /\ ~done
     /\ pc' = "c"
     /\ UNCHANGED << x, y, done >>

c == /\ pc = "c"
     /\ IF x = N
           THEN /\ done' = TRUE
                /\ pc' = "e"
           ELSE /\ pc' = "d"
                /\ done' = done
     /\ UNCHANGED << x, y >>

d == /\ pc = "d"
     /\ x' = 0
     /\ pc' = "e"
     /\ UNCHANGED << y, done >>

e == /\ pc = "e"
     /\ TRUE
     /\ pc' = "Done"
     /\ UNCHANGED << x, y, done >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == a \/ b \/ c \/ d \/ e
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
