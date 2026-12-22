---- MODULE MidLayer ----
EXTENDS Integers
CONSTANT step
VARIABLE m

Leaf == INSTANCE InnerLeaf WITH base <- step, v <- m

LOCAL Bias == 100

Step == Leaf!Inc
Val == LET m == Bias IN m + Leaf!Read
====
