---- MODULE NestFwd ----
\* Modules that follow the root in its file, as in braf: the root extends one and
\* instantiates another before either is declared. Names reach two levels down (A!B!W,
\* A!B!Ok), through parameterized instances (P(x)!Twice(P(y)!Half)), and to infix operators
\* the instantiated modules define, which a named instance cannot name by their symbols
EXTENDS NestFwdCommon
VARIABLES x, y
A == INSTANCE NestFwdMid WITH v <- x
P(k) == INSTANCE NestFwdLeaf WITH w <- k
Init == x = 0 /\ y = 0
Next == \/ x < Cap /\ x' = x + 1 /\ UNCHANGED y
        \/ A!B!Step /\ y' = A!B!W % 7 /\ UNCHANGED x
        \/ y' = P(x)!Twice(P(y)!Half) % 7 /\ UNCHANGED x
Inv == /\ A!B!W = 2 * x
       /\ A!B!Ok
       /\ A!Sum = x (+) x
       /\ A!B!Twice(y) = IF 2 * x > y THEN 2 * x - y ELSE y - 2 * x
       /\ P(y)!Twice(1) (+) 0 = IF y > 1 THEN y ELSE 2 - y
       /\ y \in 0..6
====

---- MODULE NestFwdMid ----
EXTENDS NestFwdCommon
VARIABLE v
B == INSTANCE NestFwdLeaf WITH w <- 2 * v
Sum == v (+) v
====

---- MODULE NestFwdLeaf ----
EXTENDS NestFwdCommon
VARIABLE w
a (-) b == IF a > b THEN a - b ELSE b - a
W == w
Ok == w <= 2 * Cap
Twice(k) == w (-) k
Half == w \div 2
Step == w < 2 * Cap
====

---- MODULE NestFwdCommon ----
EXTENDS Naturals
Cap == 3
a (+) b == a + b + 1
====
