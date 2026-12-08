---- MODULE ViewInitUniqueStrings ----
\* TLC enumerates Init's set in its value order, which takes strings by when it interned each,
\* not by their text: "zz_value_pr130" before "aa_value_pr130". Under VIEW V every state has
\* one view, so TLC keeps x = "zz_value_pr130" and P fails; without the VIEW, Inv first fails
\* on x = "zz_value_pr130"
VARIABLE x
Init == x \in {"zz_value_pr130", "aa_value_pr130"}
Next == UNCHANGED x
V == 0
P == <>(x = "aa_value_pr130")
Inv == x = "none"
====
