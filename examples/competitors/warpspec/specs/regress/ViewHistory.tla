----------------------------- MODULE ViewHistory -----------------------------
\* hist grows without bound, but View leaves it out, so TLC explores one state per x: the
\* first it reaches with that x
EXTENDS Naturals, Sequences

VARIABLES x, hist

Init == x = 0 /\ hist = <<>>

Up == x < 3 /\ x' = x + 1 /\ hist' = Append(hist, "up")
Down == x > 0 /\ x' = x - 1 /\ hist' = Append(hist, "down")

Next == Up \/ Down

View == <<x, x % 2 = 0>>

Inv == x \in 0..3 /\ Len(hist) >= x
=============================================================================
