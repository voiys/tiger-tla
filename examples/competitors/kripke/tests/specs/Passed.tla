---------------------------- MODULE Passed ----------------------------
\* A variable passed to an operator by name and assigned through its
\* parameter under a prime (`q' = Tail(q)` in `Pop(q)` applied to `xs`),
\* as AlternatingBit's `Lose(msgQ)`.
EXTENDS Naturals, Sequences

VARIABLES xs, ys

Pop(q)  == q # << >> /\ q' = Tail(q)
Init    == xs = <<1, 2, 3>> /\ ys = <<4>>
Next    == \/ Pop(xs) /\ UNCHANGED ys
           \/ Pop(ys) /\ UNCHANGED xs
Spec    == Init /\ [][Next]_<<xs, ys>>
======================================================================
