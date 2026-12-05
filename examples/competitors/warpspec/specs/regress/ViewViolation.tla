----------------------------- MODULE ViewViolation -----------------------------
\* hist records every step, so without View the state space is infinite; with it,
\* the counterexample to Inv is the shortest path of views, through concrete states
EXTENDS Naturals, Sequences

VARIABLES x, y, hist

Init == x = 0 /\ y = 0 /\ hist = <<>>

IncX == x < 3 /\ x' = x + 1 /\ y' = y /\ hist' = Append(hist, "x")
IncY == y < 3 /\ y' = y + 1 /\ x' = x /\ hist' = Append(hist, "y")

Next == IncX \/ IncY

View == <<x, y>>

Inv == ~(x = 2 /\ y = 1)
=============================================================================
