---- MODULE FairProcedure ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcedure {
  variables z = 0;
  procedure Bump() {
    b1:  z := z + 1;
    b2:+ await z > 0;
    b3:- return
  }
  procedure Idle() {
    i1: skip;
        return
  }
  fair process (F \in 1..2) {
    f1: call Bump();
    f2: call Idle()
  }
  fair+ process (G = 3) {
    g1: call Bump()
  }
  process (H = 4) {
    h1: call Idle()
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "bbdb5f53" /\ chksum(tla) = "e9863409")
VARIABLES pc, z, stack

vars == << pc, z, stack >>

ProcSet == (1..2) \cup {3} \cup {4}

Init == (* Global variables *)
        /\ z = 0
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "f1"
                                        [] self = 3 -> "g1"
                                        [] self = 4 -> "h1"]

b1(self) == /\ pc[self] = "b1"
            /\ z' = z + 1
            /\ pc' = [pc EXCEPT ![self] = "b2"]
            /\ stack' = stack

b2(self) == /\ pc[self] = "b2"
            /\ z > 0
            /\ pc' = [pc EXCEPT ![self] = "b3"]
            /\ UNCHANGED << z, stack >>

b3(self) == /\ pc[self] = "b3"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ z' = z

Bump(self) == b1(self) \/ b2(self) \/ b3(self)

i1(self) == /\ pc[self] = "i1"
            /\ TRUE
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ z' = z

Idle(self) == i1(self)

f1(self) == /\ pc[self] = "f1"
            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Bump",
                                                     pc        |->  "f2" ] >>
                                                 \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "b1"]
            /\ z' = z

f2(self) == /\ pc[self] = "f2"
            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Idle",
                                                     pc        |->  "Done" ] >>
                                                 \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "i1"]
            /\ z' = z

F(self) == f1(self) \/ f2(self)

g1 == /\ pc[3] = "g1"
      /\ stack' = [stack EXCEPT ![3] = << [ procedure |->  "Bump",
                                            pc        |->  "Done" ] >>
                                        \o stack[3]]
      /\ pc' = [pc EXCEPT ![3] = "b1"]
      /\ z' = z

G == g1

h1 == /\ pc[4] = "h1"
      /\ stack' = [stack EXCEPT ![4] = << [ procedure |->  "Idle",
                                            pc        |->  "Done" ] >>
                                        \o stack[4]]
      /\ pc' = [pc EXCEPT ![4] = "i1"]
      /\ z' = z

H == h1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == G \/ H
           \/ (\E self \in ProcSet: Bump(self) \/ Idle(self))
           \/ (\E self \in 1..2: F(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in 1..2 : /\ WF_vars(F(self))
                              /\ WF_vars((pc[self] # "b3") /\ Bump(self))
                              /\ SF_vars(b2(self))                              /\ WF_vars(Idle(self))
        /\ SF_vars(G) /\ SF_vars((pc[3] # "b3") /\ Bump(3))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
