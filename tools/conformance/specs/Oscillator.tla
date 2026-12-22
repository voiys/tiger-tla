---- MODULE Oscillator ----
EXTENDS Integers
VARIABLE x

Init == x = 0
Flip == x' = 1 - x
Next == Flip

SpecFair == Init /\ [][Next]_x /\ WF_x(Flip)
InfOftenOne == []<>(x = 1)
EventuallyAlwaysOne == <>[](x = 1)
====
