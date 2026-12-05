---------------------------- MODULE MapBound ----------------------------
\* a zero-based sequence typed by a TypeOK set of more than 64 functions whose value bound
\* Next steps past: the type is a claim to check, so the state past it is encoded and
\* reported as a violation
EXTENDS Integers
VARIABLE s
ZSeqs == UNION {[0..(n - 1) -> 0..2] : n \in 0..4}
Init == s = [k \in 0..1 |-> 0]
Bump == \E k \in DOMAIN s : s[k] < 3 /\ s' = [s EXCEPT ![k] = s[k] + 1]
Pop == \E n \in 2..4 : DOMAIN s = 0..(n - 1) /\ s' = [k \in 0..(n - 2) |-> s[k]]
Next == Bump \/ Pop
TypeOK == s \in ZSeqs
=============================================================================
