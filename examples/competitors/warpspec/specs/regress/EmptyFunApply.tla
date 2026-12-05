---- MODULE EmptyFunApply ----
\* The function set over the empty domain holds only the empty function, which the ELSE arm
\* would apply to a runtime key: an error TLC raises only where that arm is taken, never here
EXTENDS Naturals
VARIABLES s, x
Init == s = {} /\ x = 0
Next == \E f \in [s -> {7, 8}] :
          /\ x' = IF s = {} THEN 0 ELSE f[IF 1 \in s THEN 1 ELSE 2]
          /\ s' = IF s = {1, 2} THEN {} ELSE s \cup {IF 1 \in s THEN 2 ELSE 1}
====
