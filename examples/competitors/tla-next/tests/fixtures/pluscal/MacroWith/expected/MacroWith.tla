---- MODULE MacroWith ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm MacroWith
variables pool = {1, 2, 3}, taken = {};
macro Take(from, into)
begin
  with e \in from do
    from := from \ {e};
    into := into \cup {e};
  end with;
end macro
begin
  t1: while pool /= {} do
        Take(pool, taken);
      end while;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "813467a7" /\ chksum(tla) = "868ee1cc")
VARIABLES pc, pool, taken

vars == << pc, pool, taken >>

Init == (* Global variables *)
        /\ pool = {1, 2, 3}
        /\ taken = {}
        /\ pc = "t1"

t1 == /\ pc = "t1"
      /\ IF pool /= {}
            THEN /\ \E e \in pool:
                      /\ pool' = pool \ {e}
                      /\ taken' = (taken \cup {e})
                 /\ pc' = "t1"
            ELSE /\ pc' = "Done"
                 /\ UNCHANGED << pool, taken >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == t1
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
