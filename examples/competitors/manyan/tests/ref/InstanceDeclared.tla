---- MODULE InstanceDeclared ----
\* As SANY, an instance gives its definitions, not its constants and
\* variables: I!c names nothing, though c is substituted.
EXTENDS Naturals
VARIABLE b
I == INSTANCE Tick WITH Max <- 3, c <- b
Init == b = 0 /\ I!c = 0
Next == I!Next
====
