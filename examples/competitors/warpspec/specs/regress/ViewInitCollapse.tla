--------------------------- MODULE ViewInitCollapse ---------------------------
\* Init gives nine states but only three views: TLC counts all nine as generated
\* and keeps the first state with each view, so tag stays "a" and Inv, which only
\* a state with tag "c" fails, is never violated
EXTENDS Naturals

VARIABLES x, tag

Init == x \in 0..2 /\ tag \in {"a", "b", "c"}

Next == x < 3 /\ x' = x + 1 /\ UNCHANGED tag

View == x

Inv == tag # "c"
=============================================================================
