---- MODULE SpecAlias ----
\* A SPECIFICATION reached through definitions, one of which the cfg replaces: TLC
\* follows the replacement, here a spec that never moves x
EXTENDS Naturals
VARIABLE x

Init == x = 0
Advance == x' = 1 - x
Stay == x' = x
Core == Init /\ [][Advance]_x
Alt == Init /\ [][Stay]_x
Alias == Core
Spec == Alias

Inv == x = 0
====
