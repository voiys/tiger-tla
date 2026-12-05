---- MODULE OptionsInFile ----
EXTENDS Naturals, Sequences, TLC

(*
PlusCal options (-sf -termination)

--algorithm OptionsInFile {
  variables n = 0;
  procedure Tick() { t: n := n + 1; return }
  process (P \in 1..2) { p1: call Tick(); p2: skip }
  process (Q = 3) { q1: await n = 2 }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "493673c6" /\ chksum(tla) = "7eb8e06b")
VARIABLES pc, n, stack

vars == << pc, n, stack >>

ProcSet == (1..2) \cup {3}

Init == (* Global variables *)
        /\ n = 0
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in 1..2 -> "p1"
                                        [] self = 3 -> "q1"]

t(self) == /\ pc[self] = "t"
           /\ n' = n + 1
           /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
           /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]

Tick(self) == t(self)

p1(self) == /\ pc[self] = "p1"
            /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Tick",
                                                     pc        |->  "p2" ] >>
                                                 \o stack[self]]
            /\ pc' = [pc EXCEPT ![self] = "t"]
            /\ n' = n

p2(self) == /\ pc[self] = "p2"
            /\ TRUE
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << n, stack >>

P(self) == p1(self) \/ p2(self)

q1 == /\ pc[3] = "q1"
      /\ n = 2
      /\ pc' = [pc EXCEPT ![3] = "Done"]
      /\ UNCHANGED << n, stack >>

Q == q1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Q
           \/ (\E self \in ProcSet: Tick(self))
           \/ (\E self \in 1..2: P(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in 1..2 : SF_vars(P(self)) /\ SF_vars(Tick(self))
        /\ SF_vars(Q)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
