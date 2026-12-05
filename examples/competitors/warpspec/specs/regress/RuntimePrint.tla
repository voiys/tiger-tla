---- MODULE RuntimePrint ----
\* Print and PrintT as Next evaluates them: a print in a prefix two branches share is printed
\* once per state, Print returns its second value, and a long value wraps as TLC wraps it
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == /\ PrintT("pre")
        /\ \/ x < 2 /\ x' = x + 1 /\ PrintT(<<"A", x, {x, 7}, [a |-> x, b |-> "s"]>>)
           \/ x > 5 /\ x' = x
        /\ Print(x', "val") = "val"
        /\ PrintT([i \in 1..30 |-> i * 1000])
Inv == TRUE
====
