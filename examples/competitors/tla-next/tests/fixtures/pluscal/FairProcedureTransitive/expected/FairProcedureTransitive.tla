---- MODULE FairProcedureTransitive ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm FairProcedureTransitive {
  variables n = 0;
  procedure Leaf() { l1: n := n + 1; return }
  procedure Mid() { m1: call Leaf(); m2: return }
  procedure Unused() { u1: skip; return }
  fair process (P \in 1..2) { p1: call Mid() }
  fair+ process (Q = 3) { q1: call Leaf() }
  process (R = 4) { r1: call Unused() }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "b2b74faf" /\ chksum(tla) = "18fcf872")
VARIABLES pc, n, stack

vars == << pc, n, stack >>

ProcSet == (1..2) \cup {3} \cup {4}

Init == (* Global variables *)
        /\ n = 0
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "p1"
                                        [] self = 3 -> "q1"
                                        [] self = 4 -> "r1"]

l1(self) == /\ pc[self] = "l1"
            /\ n' = n + 1
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]

Leaf(self) == l1(self)

m1(self) == /\ pc[self] = "m1"
            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Leaf",
                                                     pc        |->  "m2" ] >>
                                                 \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "l1"]
            /\ n' = n

m2(self) == /\ pc[self] = "m2"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ n' = n

Mid(self) == m1(self) \/ m2(self)

u1(self) == /\ pc[self] = "u1"
            /\ TRUE
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ n' = n

Unused(self) == u1(self)

p1(self) == /\ pc[self] = "p1"
            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Mid",
                                                     pc        |->  "Done" ] >>
                                                 \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "m1"]
            /\ n' = n

P(self) == p1(self)

q1 == /\ pc[3] = "q1"
      /\ stack' = [stack EXCEPT ![3] = << [ procedure |->  "Leaf",
                                            pc        |->  "Done" ] >>
                                        \o stack[3]]
      /\ pc' = [pc EXCEPT ![3] = "l1"]
      /\ n' = n

Q == q1

r1 == /\ pc[4] = "r1"
      /\ stack' = [stack EXCEPT ![4] = << [ procedure |->  "Unused",
                                            pc        |->  "Done" ] >>
                                        \o stack[4]]
      /\ pc' = [pc EXCEPT ![4] = "u1"]
      /\ n' = n

R == r1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Q \/ R
           \/ (\E self \in ProcSet: Leaf(self) \/ Mid(self) \/ Unused(self))
           \/ (\E self \in 1..2: P(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in 1..2 : WF_vars(P(self)) /\ WF_vars(Mid(self)) /\ WF_vars(Leaf(self))
        /\ SF_vars(Q) /\ SF_vars(Leaf(3))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
