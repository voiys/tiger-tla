---- MODULE RecDataWalk ----
\* Tree and mutual recursion that walks a ledger the state holds: each entry names the
\* earlier entries it builds on, so splitting a call on the entries it may name never
\* bottoms out at generation time, as an entry may name itself as far as its type says.
\* Past as many nested calls as there are distinct calls a walk repeats one, where TLC's
\* evaluation never ends
EXTENDS Naturals
CONSTANT N
VARIABLE led
Ref == 0..N
Init == led = [i \in 1..N |-> [l |-> 0, r |-> 0]]
RECURSIVE Weight(_, _), Side(_, _)
Weight(f, i) == IF i = 0 THEN 1 ELSE Weight(f, f[i].l) + Side(f, f[i].r)
Side(f, i) == IF i = 0 THEN 0 ELSE Weight(f, f[i].l) + 1
Next == \E i \in 1..N, l \in Ref, r \in Ref :
          /\ l < i /\ r < i
          /\ led' = [led EXCEPT ![i] = [l |-> l, r |-> r]]
          /\ Weight(led', i) <= 4
TypeOK == led \in [1..N -> [l : Ref, r : Ref]]
Inv == \A i \in 1..N : Weight(led, i) \in 1..5
====
