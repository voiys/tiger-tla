---------------------------- MODULE Issue1Scope ----------------------------
EXTENDS Naturals, FiniteSets, FiniteSetsExt
CONSTANT A
ReduceSet(op(_, _), set, acc) ==
    LET f[s \in SUBSET set] ==
        IF s = {} THEN acc
        ELSE LET x == CHOOSE x \in s: TRUE
             IN op(x, f[s \ {x}])
    IN f[set]
Test(s) == ReduceSet(LAMBDA x, a: s[x] + a, A, 0)
Forward(op(_, _), s) == FoldSet(op, 0, s)
TestForward(s) == Forward(LAMBDA x, a: s[x] + a, A)
VARIABLE v
vars == <<v>>
Init == v = 0
Next == v' = v
Spec == Init /\ [][Next]_vars
Inv == /\ Test([k \in A |-> 1]) = 2
       /\ TestForward([k \in A |-> 1]) = 2
=====================================================================
