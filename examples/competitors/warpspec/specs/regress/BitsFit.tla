---- MODULE BitsFit ----
\* Bitwise's |, & and ^^ as TLC's Java overrides compute them; an Init value past the
\* default integer span widens the encoding; a type from a union with an infinite set is
\* taken from Init instead
EXTENDS Naturals, Bitwise
VARIABLES x, y, z
TypeOK == x \in Nat /\ y \in Nat /\ z \in Nat \cup {100}
Init == x = 40 /\ y = 1 /\ z = 100
Next == /\ y < 16
        /\ y' = y * 2
        /\ x' = (x | y) & 47
        /\ z' = IF z = 100 THEN x ^^ y ELSE z ^^ y
Inv == /\ x & 8 = 8
       /\ x | 0 = x
       /\ (x ^^ x) = 0
====
