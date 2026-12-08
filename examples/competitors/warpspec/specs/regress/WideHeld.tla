---- MODULE WideHeld ----
\* s lists x + 100 past the integer room Init's {0} gives, and once it holds 100, x + 101,
\* which creeps one round and settles: a finite set, so s widens rather than be held to its
\* room, and the successor with x = 2 fails TypeOK rather than overflow s's encoding
EXTENDS Integers
VARIABLES x, s
Init == /\ x = 0
        /\ s = {0}
Next == /\ x' = 2
        /\ s' = {IF 100 \in s THEN x + 101 ELSE x + 100}
TypeOK == x \in 0..1
====
