---- MODULE FairLabelModifiers ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairLabelModifiers {
  variables v = 0;
  fair process (W \in 1..2) {
    a:  v := v + 1;
    b:+ await v > 1;
    c:- v := 0;
    d:  skip
  }
  fair+ process (S = 3) {
    e:  v := v + 1;
    f:- v := v + 1;
    g:+ skip
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "8708ddfb" /\ chksum(tla) = "4d5ed826")
VARIABLES pc, v

vars == << pc, v >>

ProcSet == (1..2) \cup {3}

Init == (* Global variables *)
        /\ v = 0
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "a"
                                        [] self = 3 -> "e"]

a(self) == /\ pc[self] = "a"
           /\ v' = v + 1
           /\ pc' = [pc EXCEPT ![self] = "b"]

b(self) == /\ pc[self] = "b"
           /\ v > 1
           /\ pc' = [pc EXCEPT ![self] = "c"]
           /\ v' = v

c(self) == /\ pc[self] = "c"
           /\ v' = 0
           /\ pc' = [pc EXCEPT ![self] = "d"]

d(self) == /\ pc[self] = "d"
           /\ TRUE
           /\ pc' = [pc EXCEPT ![self] = "Done"]
           /\ v' = v

W(self) == a(self) \/ b(self) \/ c(self) \/ d(self)

e == /\ pc[3] = "e"
     /\ v' = v + 1
     /\ pc' = [pc EXCEPT ![3] = "f"]

f == /\ pc[3] = "f"
     /\ v' = v + 1
     /\ pc' = [pc EXCEPT ![3] = "g"]

g == /\ pc[3] = "g"
     /\ TRUE
     /\ pc' = [pc EXCEPT ![3] = "Done"]
     /\ v' = v

S == e \/ f \/ g

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == S
           \/ (\E self \in 1..2: W(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in 1..2 : WF_vars((pc[self] # "c") /\ W(self)) /\ SF_vars(b(self))
        /\ SF_vars((pc[3] # "f") /\ S)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
