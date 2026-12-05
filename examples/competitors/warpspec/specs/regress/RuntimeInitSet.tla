---- MODULE RuntimeInitSet ----
\* Only Init writes a register, which still makes the model one that writes them: off the GPU,
\* on one worker, and not resumable from a checkpoint
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(1, 5)
Next == x < 2 /\ x' = x + 1
Inv == TLCGet(1) = 5
====
