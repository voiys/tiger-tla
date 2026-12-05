---------------------------- MODULE Leveled ----------------------------
\* TLCGet("level") as TLC has it (0 in the initial predicate, the depth of
\* the state expanded in an action, of the state checked in an invariant),
\* a definition using it evaluated in each state, and TLCSet's registers.
EXTENDS Naturals, TLC

VARIABLES x, a

Lvl == TLCGet("level")

Init == x = 0 /\ a = TLCGet("level")
Next == x < 3 /\ x' = x + 1 /\ a' = Lvl
Spec == Init /\ [][Next]_<<x, a>>

Taken  == a = x
Depth  == Lvl = x + 1
Stored == TLCSet(1, x) /\ TLCGet(1) = x
======================================================================
