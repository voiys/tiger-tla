---------------------------- MODULE AcCdot ----------------------------
\* an ACTION_CONSTRAINT reads the source state's unprimed variables, not the
\* state the first action of \cdot produced
EXTENDS Integers
VARIABLE x
Init == x = 0
A == x' = x + 1
Next == x < 2 /\ (A \cdot A)
AC == x = 0
=============================================================================
