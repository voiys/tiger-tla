---------------------------- MODULE MapZSeq ----------------------------
\* functions whose domain changes at run time: zero-based sequences typed from a TypeOK set
\* of more than 64 of them, a function whose domain Init gives per initial state, both
\* shrunk by rebuilding them over a smaller runtime domain
EXTENDS Integers, FiniteSets, TLC
VARIABLES s, f, i
ZSeqs == UNION {[0..(n - 1) -> 0..2] : n \in 0..4}
ZLen(z) == Cardinality(DOMAIN z)
Rev(z) == [k \in DOMAIN z |-> z[ZLen(z) - 1 - k]]
Init == /\ s \in ZSeqs
        /\ f = [k \in 0..ZLen(s) |-> -1]
        /\ i = 0
\* f[i + 1] is the sum of s[0..i] plus i + 1, so f[k] - f[k - 1] - 1 recovers s[k - 1]
Step == /\ i < ZLen(s)
        /\ f' = [f EXCEPT ![i + 1] = f[i] + s[i] + 1]
        /\ i' = i + 1
        /\ UNCHANGED s
Drop == /\ i = ZLen(s)
        /\ i > 0
        /\ s' = [k \in DOMAIN s \ {i - 1} |-> s[k]]
        /\ f' = [k \in DOMAIN f \ {i} |-> f[k]]
        /\ i' = i - 1
Next == Step \/ Drop
TypeOK == /\ s \in ZSeqs
          /\ f \in [0..ZLen(s) -> -1..12]
          /\ i \in 0..ZLen(s)
Inv == /\ Rev(Rev(s)) = s
       /\ (s = <<>>) <=> (DOMAIN s = {})
       /\ (s = (0 :> 2)) => (ZLen(s) = 1 /\ Rev(s) = s)
       /\ f[0] = -1
       /\ \A k \in 1..i : f[k] - f[k - 1] - 1 = s[k - 1]
       /\ \A k \in DOMAIN f : k > i => f[k] = -1
\* violated once a three-element sequence of twos is half summed
Bad == ~(ZLen(s) = 3 /\ \A k \in DOMAIN s : s[k] = 2) \/ f[2] < 5
=============================================================================
