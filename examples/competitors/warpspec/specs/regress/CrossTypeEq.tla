---- MODULE CrossTypeEq ----
\* Equality across kinds: an untyped model value is unequal to tuples, records, sets,
\* integers and strings, so `=` is FALSE and `#` is TRUE
EXTENDS Naturals, Sequences
CONSTANTS m, None
VARIABLES x, r, s, n, y
Init == /\ x = <<1, 2>>
        /\ r = [a |-> 1]
        /\ s = {1}
        /\ n = 0
        /\ y = None
Next == \/ /\ n < 3
           /\ x' = IF x = m THEN <<9, 9>> ELSE <<x[2], n>>
           /\ r' = IF r # m THEN [r EXCEPT !.a = n] ELSE r
           /\ s' = IF s = m \/ {} = m THEN {} ELSE s \cup {n}
           /\ n' = n + 1
           /\ y' = IF y = None THEN <<n>> ELSE None
        \/ /\ y # None
           /\ y = <<0>>
           /\ y' = None
           /\ UNCHANGED <<x, r, s, n>>
        \/ /\ n = 3 /\ UNCHANGED <<x, r, s, n, y>>
Inv == /\ <<1, 2>> # m
       /\ m # x
       /\ (r = m) = FALSE
       /\ s # m
       /\ "a" # m
       /\ n # m
       /\ (y = None) \/ (y # m)
       /\ (x = <<9, 9>>) = FALSE
====
