---- MODULE JavaEffects ----
\* What TLC does with its Java operators beyond their values: it computes constant
\* definitions before the ASSUMEs (P prints first), reads a register at each use, and
\* goes on past TLCSet("exit", FALSE)
EXTENDS Naturals, Sequences, TLC, Json

VARIABLE x

P == PrintT("def P")
R == TLCGet(1)
S == TLCSet(1, 7)

ASSUME PrintT("assume 1")
ASSUME TLCSet(1, 1) /\ R = 1 /\ TLCSet(1, 2) /\ R = 2
ASSUME S /\ R = 7
ASSUME TLCSet(1, 3)
ASSUME S /\ R = 7
ASSUME ToJsonObject(<<>>) = "{}"
ASSUME ToJsonArray([i \in 2..3 |-> i]) = "{\"2\":2,\"3\":3}"

Init == x = 0
Next == x < 3 /\ x' = x + 1 /\ TLCSet("exit", FALSE)
Inv == x <= 3
====
