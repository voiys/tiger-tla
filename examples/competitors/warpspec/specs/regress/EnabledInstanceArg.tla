---- MODULE EnabledInstanceArg ----
EXTENDS Naturals
VARIABLE x
I == INSTANCE EnabledInstanceArgInner WITH u <- x, v <- x
Init == x \in 1..2
Next == x' = 3 - x
InvG == I!G
InvH == I!H
InvL == I!L
====
