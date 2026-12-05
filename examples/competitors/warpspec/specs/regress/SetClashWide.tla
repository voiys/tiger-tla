------------------------------ MODULE SetClashWide ------------------------------
\* sets over universes of hundreds of tuples: TLC compares <<0, 0>> with <<TRUE, 0>> and stops
EXTENDS Integers
VARIABLES s, t
IntKeys == {<<i, j>> : i \in 0..15, j \in 0..16}
BoolKeys == {<<b, j>> : b \in BOOLEAN, j \in 0..128}
TypeOK == s \in SUBSET IntKeys /\ t \in SUBSET BoolKeys
Init == /\ s \in {{<<0, 0>>}, {<<0, 1>>}}
        /\ t = {<<TRUE, 0>>}
Next == UNCHANGED <<s, t>>
Inv == s /= t
=============================================================================
