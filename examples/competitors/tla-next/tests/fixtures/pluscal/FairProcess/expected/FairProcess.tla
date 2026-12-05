---- MODULE FairProcess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcess
variables tok = 0;
fair process Weak \in 1..2
begin
  wk1: await tok = 0;
       tok := self;
  wk2: tok := 0;
end process
fair+ process Strong \in 3..4
begin
  st1: await tok = 0;
       tok := self;
  st2: tok := 0;
end process
process Unfair = 5
begin
  un1: tok := 0;
end process
fair process One = 6
begin
  on1: skip;
end process
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "c66c5b66" /\ chksum(tla) = "69421844")
VARIABLES pc, tok

vars == << pc, tok >>

ProcSet == (1..2) \cup (3..4) \cup {5} \cup {6}

Init == (* Global variables *)
        /\ tok = 0
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "wk1"
                                        [] self \in 3..4 -> "st1"
                                        [] self = 5 -> "un1"
                                        [] self = 6 -> "on1"]

wk1(self) == /\ pc[self] = "wk1"
             /\ tok = 0
             /\ tok' = self
             /\ pc' = [pc EXCEPT ![self] = "wk2"]

wk2(self) == /\ pc[self] = "wk2"
             /\ tok' = 0
             /\ pc' = [pc EXCEPT ![self] = "Done"]

Weak(self) == wk1(self) \/ wk2(self)

st1(self) == /\ pc[self] = "st1"
             /\ tok = 0
             /\ tok' = self
             /\ pc' = [pc EXCEPT ![self] = "st2"]

st2(self) == /\ pc[self] = "st2"
             /\ tok' = 0
             /\ pc' = [pc EXCEPT ![self] = "Done"]

Strong(self) == st1(self) \/ st2(self)

un1 == /\ pc[5] = "un1"
       /\ tok' = 0
       /\ pc' = [pc EXCEPT ![5] = "Done"]

Unfair == un1

on1 == /\ pc[6] = "on1"
       /\ TRUE
       /\ pc' = [pc EXCEPT ![6] = "Done"]
       /\ tok' = tok

One == on1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Unfair \/ One
           \/ (\E self \in 1..2: Weak(self))
           \/ (\E self \in 3..4: Strong(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in 1..2 : WF_vars(Weak(self))
        /\ \A self \in 3..4 : SF_vars(Strong(self))
        /\ WF_vars(One)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
