---- MODULE BoxFork ----
\* A [][A]_v property whose A conjoins 36 implications, so walking it as an action forks into
\* 2^36 branches; past the cap the step stages A as one Boolean, as TLC evaluates it
EXTENDS Integers
CONSTANT N
VARIABLES pc
vars == <<pc>>
ProcSet == 1..N
Init == pc = [p \in ProcSet |-> "b0"]
b0(self) == pc[self] = "b0" /\ pc' = [pc EXCEPT ![self] = "b1"]
b1 == (\A p \in ProcSet : pc[p] = "b1") /\ pc' = [p \in ProcSet |-> "b0"]
Next == (\E p \in ProcSet : b0(p)) \/ b1
Spec == Init /\ [][Next]_vars
Holds == [][\A p, q \in ProcSet : pc[p] = "b0" /\ pc[q] = "b1" => pc'[q] = "b1"]_vars
Fails == [][\A p, q \in ProcSet : pc[p] = "b0" /\ pc[q] = "b1" => pc'[q] = "b0"]_vars
====
