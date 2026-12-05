---- MODULE SparseDiffEmpty ----
\* a \ b tests only the members a holds against b, so a Boolean a may hold but does not
\* is never compared with b's integers
EXTENDS Naturals
VARIABLE a, b
Init == a = {} /\ b = {0}
Next == UNCHANGED <<a, b>>
TypeOK == /\ a \subseteq BOOLEAN
          /\ b \subseteq 0..9999
Inv == a \ b = {}
====
