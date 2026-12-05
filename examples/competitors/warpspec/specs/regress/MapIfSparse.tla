---- MODULE MapIfSparse ----
\* IF choosing between two functions over one sparse set
EXTENDS Naturals
VARIABLE s, flip
Init == s = {1, 2} /\ flip = TRUE
Next == UNCHANGED s /\ flip' = ~flip
TypeOK == s \subseteq 1..10000 /\ flip \in BOOLEAN
Inv == LET f == IF flip THEN [i \in s |-> i] ELSE [i \in s |-> i * 2]
       IN f[2] = IF flip THEN 2 ELSE 4
====
