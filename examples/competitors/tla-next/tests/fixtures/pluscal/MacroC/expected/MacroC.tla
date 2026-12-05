---- MODULE MacroC ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm MacroC {
  variables sem = 1, owner = [i \in 1..2 |-> FALSE];
  macro P(s) { await s > 0; s := s - 1 }
  macro V(s) { s := s + 1 }
  macro Mark(i, val) {
    if (val) { owner[i] := TRUE } else { owner[i] := FALSE }
  }
  process (Proc \in 1..2) {
    enter: P(sem);
           Mark(self, TRUE);
    exit:  Mark(self, FALSE);
           V(sem)
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "8e68461f" /\ chksum(tla) = "a47fe49a")
VARIABLES pc, sem, owner

vars == << pc, sem, owner >>

ProcSet == (1..2)

Init == (* Global variables *)
        /\ sem = 1
        /\ owner = [i \in 1..2 |-> FALSE]
        /\ pc = [self \in ProcSet |-> "enter"]

enter(self) == /\ pc[self] = "enter"
               /\ sem > 0
               /\ sem' = sem - 1
               /\ IF TRUE
                     THEN /\ owner' = [owner EXCEPT ![self] = TRUE]
                     ELSE /\ owner' = [owner EXCEPT ![self] = FALSE]
               /\ pc' = [pc EXCEPT ![self] = "exit"]

exit(self) == /\ pc[self] = "exit"
              /\ IF FALSE
                    THEN /\ owner' = [owner EXCEPT ![self] = TRUE]
                    ELSE /\ owner' = [owner EXCEPT ![self] = FALSE]
              /\ sem' = sem + 1
              /\ pc' = [pc EXCEPT ![self] = "Done"]

Proc(self) == enter(self) \/ exit(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in 1..2: Proc(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
