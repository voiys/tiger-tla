---------------------------- MODULE AcCdotMemo ----------------------------
\* ACTION_CONSTRAINT after \cdot reads the source state even through a memoized operator
EXTENDS Integers
VARIABLE x
Value == x
Init == x = 0
A == x < 2 /\ x' = Value + 1
Next == A \cdot A
AC == Value = 0
=============================================================================
