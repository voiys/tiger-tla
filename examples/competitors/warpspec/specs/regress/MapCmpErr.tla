---------------------------- MODULE MapCmpErr ----------------------------
\* TLC stops comparing a function with a value that is no function, and testing one that
\* is no sequence or record against Seq(S) or a record set, rather than finding them unequal
EXTENDS Naturals, Sequences
VARIABLE f
Init == f \in {<<>>, [i \in {0} |-> 1]}
Next == UNCHANGED f
CmpInt == f /= 1
InNat == f \notin Nat
InSeq == f \in Seq(Nat) \/ TRUE
InRec == f \in [a : Nat] \/ TRUE
=============================================================================
