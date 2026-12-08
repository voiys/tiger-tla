---- MODULE RedFableExceptAlias ----
EXTENDS Integers
VARIABLES pc, f, r
vars == <<pc, f, r>>
Init == pc = 0 /\ f = [i \in 0..2 |-> 0] /\ r = [a |-> <<0, 0>>, b |-> 0]
Alias == pc = 0 /\ pc' = 1 /\ r' = r /\ \E i \in 0..2, j \in 0..2 : f' = [f EXCEPT ![i] = 1, ![j] = @ + 1]
Nest == pc = 1 /\ pc' = 2 /\ f' = [f EXCEPT ![7] = 9] /\ r' = [r EXCEPT !.a[1] = @ + 1, !.a[3] = 5, !.b = @ - 1]
Halt == pc = 2 /\ UNCHANGED vars
Next == Alias \/ Nest \/ Halt
SumInv == (pc >= 1) => (f[0] + f[1] + f[2] = 2)
ShapeInv == (pc >= 1) => ((\E i \in 0..2 : f[i] = 2) \/ (\E i \in 0..2, j \in 0..2 : i # j /\ f[i] = 1 /\ f[j] = 1))
NestInv == (pc = 2) => (r = [a |-> <<1, 0>>, b |-> -1] /\ DOMAIN f = 0..2 /\ DOMAIN r.a = 1..2)
====
