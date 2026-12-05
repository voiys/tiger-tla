------------------------------ MODULE SimPost ------------------------------
\* POSTCONDITION after a simulation, which reads TLCGet("stats")'s
\* simulation fields.
EXTENDS Naturals, TLC

VARIABLE x

Init == x = 0
Next == x' = (x + 1) % 5

Post == PrintT(TLCGet("stats")) /\ TLCGet("stats").traces = 3
PostFalse == TLCGet("stats").traces = 4
=============================================================================
