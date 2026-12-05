---- MODULE RuntimeLevel ----
\* TLCGet("level") where TLC evaluates it: 0 in Init, a state's level in the CONSTRAINT and
\* the invariants on it, and the level of the state Next expands; PrintT shows each
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ PrintT(<<"init", TLCGet("level")>>)
Next == /\ x' = x + 1
        /\ PrintT(<<"next", x, TLCGet("level")>>)
Con == PrintT(<<"con", x, TLCGet("level")>>) /\ TLCGet("level") < 4
Inv == PrintT(<<"inv", x, TLCGet("level")>>)
====
