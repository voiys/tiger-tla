---- MODULE PcAndStackNames ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm PcAndStackNames {
  variables x = 0;
  procedure Q(p) variable l = p; { q1: x := l; return }
  process (A \in {1, 2}) variable l = 0; {
    a1: call Q(self);
    a2: l := x;
        if (l = 1) { goto Done } else { goto a1 }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "8ab707de" /\ chksum(tla) = "6ec51856")
\* Process variable l of process A at line 8 col 35 changed to l_
CONSTANT defaultInitValue
VARIABLES pc, x, stack, p, l, l_

vars == << pc, x, stack, p, l, l_ >>

ProcSet == ({1, 2})

Init == (* Global variables *)
        /\ x = 0
        (* Procedure Q *)
        /\ p = [ self \in ProcSet |-> defaultInitValue]
        /\ l = [ self \in ProcSet |-> p[self]]
        (* Process A *)
        /\ l_ = [self \in {1, 2} |-> 0]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> "a1"]

q1(self) == /\ pc[self] = "q1"
            /\ x' = l[self]
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ l' = [l EXCEPT ![self] = Head(stack[self]).l]
            /\ p' = [p EXCEPT ![self] = Head(stack[self]).p]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ l_' = l_

Q(self) == q1(self)

a1(self) == /\ pc[self] = "a1"
            /\ /\ p' = [p EXCEPT ![self] = self]
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Q",
                                                        pc        |->  "a2",
                                                        l         |->  l[self],
                                                        p         |->  p[self] ] >>
                                                    \o stack[self]]
            /\ l' = [l EXCEPT ![self] = p'[self]]
            /\ pc' = [pc EXCEPT ![self] = "q1"]
            /\ UNCHANGED << x, l_ >>

a2(self) == /\ pc[self] = "a2"
            /\ l_' = [l_ EXCEPT ![self] = x]
            /\ IF l_'[self] = 1
                  THEN /\ pc' = [pc EXCEPT ![self] = "Done"]
                  ELSE /\ pc' = [pc EXCEPT ![self] = "a1"]
            /\ UNCHANGED << x, stack, p, l >>

A(self) == a1(self) \/ a2(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in ProcSet: Q(self))
           \/ (\E self \in {1, 2}: A(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
