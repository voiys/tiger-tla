---- MODULE FairMinusLabelsMany ----
EXTENDS Naturals, Sequences, TLC
CONSTANT N

(*
--algorithm FairMinusLabelsMany {
  variables v = 0;
  fair process (W \in 1..2) {
    a:- v := v + 1;
    b:- v := v + 1;
    c:+ v := v + 1;
    d:+ skip
  }
  fair process (S = N + 1) {
    e:- v := v + 1;
    f:+ skip
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "14b3e7fb" /\ chksum(tla) = "bc13f4a1")
VARIABLES pc, v

vars == << pc, v >>

ProcSet == (1..2) \cup {N + 1}

Init == (* Global variables *)
        /\ v = 0
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "a"
                                        [] self = N + 1 -> "e"]

a(self) == /\ pc[self] = "a"
           /\ v' = v + 1
           /\ pc' = [pc EXCEPT ![self] = "b"]

b(self) == /\ pc[self] = "b"
           /\ v' = v + 1
           /\ pc' = [pc EXCEPT ![self] = "c"]

c(self) == /\ pc[self] = "c"
           /\ v' = v + 1
           /\ pc' = [pc EXCEPT ![self] = "d"]

d(self) == /\ pc[self] = "d"
           /\ TRUE
           /\ pc' = [pc EXCEPT ![self] = "Done"]
           /\ v' = v

W(self) == a(self) \/ b(self) \/ c(self) \/ d(self)

e == /\ pc[N + 1] = "e"
     /\ v' = v + 1
     /\ pc' = [pc EXCEPT ![N + 1] = "f"]

f == /\ pc[N + 1] = "f"
     /\ TRUE
     /\ pc' = [pc EXCEPT ![N + 1] = "Done"]
     /\ v' = v

S == e \/ f

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == S
           \/ (\E self \in 1..2: W(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in 1..2 : /\ WF_vars((pc[self] \notin {"a", "b"}) /\ W(self))
                              /\ SF_vars(c(self)) /\ SF_vars(d(self))
        /\ WF_vars((pc[N + 1] # "e") /\ S) /\ SF_vars(f)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
