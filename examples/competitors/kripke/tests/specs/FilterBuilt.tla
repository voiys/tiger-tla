---- MODULE FilterBuilt ----
\* Filters over Nat that read the state being built, tested as TLC's
\* SetPredValue tests them: inside a set of records or functions too.
EXTENDS Naturals
VARIABLES x, y, f
Init == /\ x = 3 /\ y = 4
        /\ [a |-> y] \in [a : {n \in Nat : n > x}]
        /\ f = [i \in {1, 2} |-> i + x]
        /\ f \in [{1, 2} -> {n \in Nat : n > x}]
Next == /\ x < 5 /\ x' = x + 1 /\ y' = y + 1
        /\ [a |-> y'] \in [a : {n \in Nat : n > x'}]
        /\ f' = [i \in {1, 2} |-> i + x']
        /\ f' \in [{1, 2} -> {n \in Nat : n > x'}]
        /\ ~ ([a |-> x'] \in [a : {n \in Nat : n > x'}])
====
