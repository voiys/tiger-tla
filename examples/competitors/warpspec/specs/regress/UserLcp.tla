---------------------------- MODULE UserLcp ----------------------------
\* a module's own LongestCommonPrefix is not SequencesExt's, so its definition applies
EXTENDS Integers, Sequences
VARIABLE x
LongestCommonPrefix(S) == 42
Init == x = 0
Next == x < 2 /\ x' = x + 1
Inv == LongestCommonPrefix({<<x>>, <<x, 1>>}) = 42
=============================================================================
