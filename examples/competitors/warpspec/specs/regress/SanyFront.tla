---------------------------- MODULE SanyFront ----------------------------
\* specs SANY accepts that the tla-mc front end did not parse, or read differently:
\* a proof after a named theorem, a definition after that proof, Bitwise's infix |,
\* a non-ASCII string, binary - above + (a + b - c is a + (b - c)), and a nested
\* module the root instantiates
EXTENDS Naturals, Bitwise, TLAPS

---- MODULE Counter ----
CONSTANT Limit
VARIABLE n
Step == n < Limit /\ n' = n + 1
====

VARIABLES x, y, tag, n

C == INSTANCE Counter WITH Limit <- 3

TypeOK == /\ x \in 0..7
          /\ y \in 0..7
          /\ tag \in {"▵", "◇"}
          /\ n \in 0..3

THEOREM Typed == TypeOK
<1>1. TypeOK
  OMITTED
<1>2. QED
  BY <1>1

\* after the proof, so a parser that reads past the statement loses it
Flip(t) == IF t = "▵" THEN "◇" ELSE "▵"

Init == x = 0 /\ y = 7 /\ tag = "▵" /\ n = 0

Next == \/ /\ x' = (x | 2) - 1 + 1
           /\ y' = (y + 8 - 2 + 1 - 1) % 8
           /\ tag' = Flip(tag)
           /\ UNCHANGED n
        \/ /\ C!Step
           /\ x' = (x | 1)
           /\ UNCHANGED <<y, tag>>


Inv == /\ y >= 0
       /\ (tag = "▵") \/ (tag = "◇")
       /\ 3 + 4 - 2 = 5
=============================================================================
