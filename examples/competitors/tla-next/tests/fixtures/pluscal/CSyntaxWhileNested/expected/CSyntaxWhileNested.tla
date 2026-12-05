---- MODULE CSyntaxWhileNested ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm CSyntaxWhileNested {
  variables i = 0, j = 0, sum = 0;
  {
    outer: while (i < 2) {
      j := 0;
      inner: while (j < 2) {
        sum := sum + 1;
        j := j + 1
      };
      i := i + 1
    };
    fin: assert sum = 4
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "6756bfd5" /\ chksum(tla) = "7f7e6285")
VARIABLES pc, i, j, sum

vars == << pc, i, j, sum >>

Init == (* Global variables *)
        /\ i = 0
        /\ j = 0
        /\ sum = 0
        /\ pc = "outer"

outer == /\ pc = "outer"
         /\ IF i < 2
               THEN /\ j' = 0
                    /\ pc' = "inner"
               ELSE /\ pc' = "fin"
                    /\ j' = j
         /\ UNCHANGED << i, sum >>

inner == /\ pc = "inner"
         /\ IF j < 2
               THEN /\ sum' = sum + 1
                    /\ j' = j + 1
                    /\ pc' = "inner"
                    /\ i' = i
               ELSE /\ i' = i + 1
                    /\ pc' = "outer"
                    /\ UNCHANGED << j, sum >>

fin == /\ pc = "fin"
       /\ Assert(sum = 4, "Failure of assertion at line 16, column 10.")
       /\ pc' = "Done"
       /\ UNCHANGED << i, j, sum >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == outer \/ inner \/ fin
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
