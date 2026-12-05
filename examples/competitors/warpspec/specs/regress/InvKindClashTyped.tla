---- MODULE InvKindClashTyped ----
\* a typed model value compared with a set raises TLC's error on the first state
CONSTANT m
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {x} # m
====
