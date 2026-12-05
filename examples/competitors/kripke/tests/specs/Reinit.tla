---------------------------- MODULE Reinit ----------------------------
\* An action replaced in the configuration (`Init <- MCInit`), walked as
\* the replacement, its assignments included.
EXTENDS Naturals

VARIABLES x, y

Init   == x \in 0..5 /\ y = 0
MCInit == x \in {0, 1} /\ y = x
Next   == x' = (x + 1) % 6 /\ y' = y
Spec   == Init /\ [][Next]_<<x, y>>
======================================================================
