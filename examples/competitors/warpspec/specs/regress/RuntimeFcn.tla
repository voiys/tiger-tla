---- MODULE RuntimeFcn ----
\* Functions [x \in S |-> e] over sets known only at run time: a bitset of nodes and a
\* sparse set of records from a 10,000-value universe; applied, compared, ranged over
\* by DOMAIN, tested against a function set, and stored into a variable
EXTENDS Naturals, FiniteSets
VARIABLES up, msgs, load
Node == 1..5
Msg == [from : 1..100, to : 1..100]
TypeOK == /\ up \subseteq Node
          /\ msgs \subseteq Msg
          /\ Cardinality(msgs) <= 3
          /\ load \in [Node -> 0..10]
Init == /\ up = {1, 2}
        /\ msgs = {[from |-> 1, to |-> 2]}
        /\ load = [n \in Node |-> 0]
Weight(S) == [x \in S |-> x * 2]
Age(M) == [m \in M |-> m.from + m.to]
Start(n) == /\ n \notin up
            /\ up' = up \cup {n}
            /\ msgs' = IF Cardinality(msgs) < 3
                         THEN msgs \cup {[from |-> n, to |-> 100 - n]}
                         ELSE msgs
            /\ UNCHANGED load
Stop(n) == /\ n \in up
           /\ Cardinality(up) > 1
           /\ up' = up \ {n}
           /\ LET w == Weight(up) IN
                load' = [k \in Node |-> IF k \in DOMAIN w THEN w[k] ELSE load[k]]
           /\ UNCHANGED msgs
Drain == /\ msgs # {}
         /\ LET a == Age(msgs)
                m == CHOOSE x \in DOMAIN a : \A y \in DOMAIN a : a[x] <= a[y]
            IN msgs' = msgs \ {m}
         /\ UNCHANGED <<up, load>>
Next == (\E n \in Node : Start(n) \/ Stop(n)) \/ Drain
Inv == /\ DOMAIN Weight(up) = up
       /\ \A n \in up : Weight(up)[n] = 2 * n
       /\ Weight(up) \in [up -> 0..10]
       /\ Weight(up) = [x \in up |-> x + x]
       /\ Age(msgs) \in [msgs -> 2..200]
       /\ \A m \in DOMAIN Age(msgs) : Age(msgs)[m] = m.from + m.to
       /\ up = Node => Weight(up) = [n \in Node |-> 2 * n]
Calm == \A n \in Node : load[n] < 8
====
