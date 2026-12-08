---- MODULE Labels ----
\* A label names a part of a definition, D!L, through an instance too
\* (I!D!L); an instance in a LET is the module's, as TLC's TTrace specs
\* use it.
EXTENDS Naturals
VARIABLE x
---- MODULE Lim ----
VARIABLE y
Cap == Low :: y < 3
====
I == INSTANCE Lim WITH y <- x
Step == /\ Guard :: I!Cap!Low
        /\ x' = LET J == INSTANCE Lim WITH y <- x + 1 IN IF J!Cap THEN x + 1 ELSE x + 2
Init == x = 0
Next == Step
Inv == Step!Guard => x < 3
====
