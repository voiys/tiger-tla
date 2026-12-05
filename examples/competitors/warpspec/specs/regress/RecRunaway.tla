---- MODULE RecRunaway ----
\* Recursion that never bottoms out on a reachable state: TLC stops with a Java
\* StackOverflowError while evaluating Inv, and the generated loop with its iteration
\* limit is an evaluation error at the same state
EXTENDS Naturals
RECURSIVE Spin(_)
Spin(S) == IF S = {} THEN 0 ELSE Spin(S)
VARIABLE s
Init == s = {}
Next == s' = IF s = {} THEN {1} ELSE {}
Inv == Spin(s) = 0
====
