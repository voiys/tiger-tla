---- MODULE EitherP ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm EitherP
variables x = 0, path = "";
begin
  e1: either
        x := 1; path := "a";
      or
        x := 2; path := "b";
      or
        await x > 5; path := "c";
      end either;
  e2: either
        x := x + 10;
  e3:   x := x + 100;
      or
        skip;
      end either;
  e4: assert x > 0;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "a120120" /\ chksum(tla) = "739addfa")
VARIABLES pc, x, path

vars == << pc, x, path >>

Init == (* Global variables *)
        /\ x = 0
        /\ path = ""
        /\ pc = "e1"

e1 == /\ pc = "e1"
      /\ \/ /\ x' = 1
            /\ path' = "a"
         \/ /\ x' = 2
            /\ path' = "b"
         \/ /\ x > 5
            /\ path' = "c"
            /\ x' = x
      /\ pc' = "e2"

e2 == /\ pc = "e2"
      /\ \/ /\ x' = x + 10
            /\ pc' = "e3"
         \/ /\ TRUE
            /\ pc' = "e4"
            /\ x' = x
      /\ path' = path

e3 == /\ pc = "e3"
      /\ x' = x + 100
      /\ pc' = "e4"
      /\ path' = path

e4 == /\ pc = "e4"
      /\ Assert(x > 0, "Failure of assertion at line 21, column 7.")
      /\ pc' = "Done"
      /\ UNCHANGED << x, path >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == e1 \/ e2 \/ e3 \/ e4
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
