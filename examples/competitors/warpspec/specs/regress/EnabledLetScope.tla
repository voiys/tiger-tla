---- MODULE EnabledLetScope ----
\* ENABLED of a LET in an instance whose substitutions make u and v one variable
EXTENDS Naturals
VARIABLE x
I == INSTANCE EnabledLetScopeInner WITH u <- x, v <- x
Init == x = 1
Next == UNCHANGED x
InvInside == I!Inside
InvOutside == I!Outside
InvMiss == ~I!Inside
====
