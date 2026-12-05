---- MODULE FairMultilineId ----
EXTENDS Naturals, TLC

(*
--algorithm FairMultilineId {
  fair process (Owner = 2 +
                        1) { turn:- skip }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "56de3de4" /\ chksum(tla) = "119b608c")
VARIABLE pc

vars == << pc >>

ProcSet == {2 +
            1}

Init == /\ pc = [self \in ProcSet |-> "turn"]

turn == /\ pc[2 +
              1] = "turn"
        /\ TRUE
        /\ pc' = [pc EXCEPT ![2 +
                              1] = "Done"]

Owner == turn

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Owner
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ LET self == 2 +
                       1
           IN WF_vars((pc[self] # "turn") /\ Owner)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
