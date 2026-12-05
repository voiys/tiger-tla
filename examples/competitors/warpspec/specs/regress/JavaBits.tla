---- MODULE JavaBits ----
\* Bitwise's shiftR and Not as TLC's Java computes them, on 32-bit ints: a logical shift
\* and a complement up to the highest set bit, which differ from the TLA+ definitions for
\* a negative argument
EXTENDS Integers, Bitwise
VARIABLE x

Init == x = -3

Next == x < 5 /\ x' = x + 2

Inv == /\ shiftR(x, 1) = CASE x = -3 -> 2147483646
                           [] x = -1 -> 2147483647
                           [] OTHER -> x \div 2
       /\ shiftR(x, 33) = shiftR(x, 1)
       /\ Not(x) = IF x = 5 THEN 2 ELSE 0
====
