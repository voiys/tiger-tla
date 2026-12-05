---- MODULE InvKindClash ----
\* an invariant comparing an integer with a string raises TLC's error on the first state,
\* rather than stopping generation
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == x # "s"
====
