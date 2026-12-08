---- MODULE RedAstraLazyBranches ----
EXTENDS Integers
VARIABLE x
F == [i \in {0} |-> i]
Bad == (1 \div 0) = 0
Miss == F[99] = 0
Init == x = 0
Next == /\ (x = 0 \/ Miss)
        /\ x' = (IF x = 0 THEN 0 ELSE 1 \div 0)
Inv == /\ ~(FALSE /\ Bad)
       /\ (x # 0 => Miss)
       /\ CASE x = 0 -> TRUE [] OTHER -> Bad
====
