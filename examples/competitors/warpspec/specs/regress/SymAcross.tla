---- MODULE SymAcross ----
\* SYMMETRY over a set of pairs wider than one word: an image's first word can tie with the
\* least image's or beat it while a later word loses, so the comparison crosses words
EXTENDS TLC, Naturals
CONSTANTS a, b, c
VARIABLE s
P == {a, b, c}
U == P \X (1..23)
Init == s = {}
TypeOK == s \in SUBSET U
Put == s = {} /\ \E elem \in U : s' = {elem}
Clear == s # {} /\ s' = {}
Next == Put \/ Clear
Perms == Permutations(P)
====
