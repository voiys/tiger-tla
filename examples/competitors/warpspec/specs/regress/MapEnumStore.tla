---------------------------- MODULE MapEnumStore ----------------------------
\* g is one of two constant functions, and the one it never holds has a key f's type lacks:
\* storing g in f stops the run only where g holds that one
EXTENDS Integers
VARIABLES f, g
TypeOK == /\ f \in UNION {[d -> {0, 1, 2}] : d \in SUBSET 0..3}
          /\ g \in {<<>>, [i \in {4} |-> 1]}
Init == /\ f = [i \in {0} |-> 0]
        /\ g = <<>>
Next == /\ DOMAIN g = {}
        /\ f' = g
        /\ UNCHANGED g
=============================================================================
