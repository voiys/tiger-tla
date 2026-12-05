---- MODULE RecAgeBound ----
\* msgs is typed by TypeOK's `[id : {1, 2}, age : Int]` and its members' age bounds: a bitset
\* over the eight records with an age in 0..3
EXTENDS Integers
VARIABLE msgs
TypeOK == /\ msgs \subseteq [id : {1, 2}, age : Int]
          /\ \A m \in msgs : 0 <= m.age /\ m.age <= 3
Init == msgs = {}
Next == \/ \E i \in {1, 2} : msgs' = msgs \cup {[id |-> i, age |-> 0]}
        \/ msgs' = {[id |-> m.id, age |-> m.age + 1] : m \in {m \in msgs : m.age < 3}}
====
