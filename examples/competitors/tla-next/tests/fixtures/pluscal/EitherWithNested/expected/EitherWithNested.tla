---- MODULE EitherWithNested ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm EitherWithNested
variables x = 0, y = 0;
begin
  a: either
       with i \in 1..2 do
         either x := i; or y := i; end either;
       end with;
     or
       if x = 0 then
         with j \in {3, 4} do x := j; y := j; end with;
       end if;
     end either;
  b: assert x + y > 0;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "93f10114" /\ chksum(tla) = "37ab57d4")
VARIABLES pc, x, y

vars == << pc, x, y >>

Init == (* Global variables *)
        /\ x = 0
        /\ y = 0
        /\ pc = "a"

a == /\ pc = "a"
     /\ \/ /\ \E i \in 1..2:
                \/ /\ x' = i
                   /\ y' = y
                \/ /\ y' = i
                   /\ x' = x
        \/ /\ IF x = 0
                 THEN /\ \E j \in {3, 4}:
                           /\ x' = j
                           /\ y' = j
                 ELSE /\ TRUE
                      /\ UNCHANGED << x, y >>
     /\ pc' = "b"

b == /\ pc = "b"
     /\ Assert(x + y > 0, "Failure of assertion at line 17, column 6.")
     /\ pc' = "Done"
     /\ UNCHANGED << x, y >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == a \/ b
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
