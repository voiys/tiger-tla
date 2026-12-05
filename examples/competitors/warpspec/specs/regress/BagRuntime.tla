---- MODULE BagRuntime ----
EXTENDS Naturals, Bags
VARIABLE x
Init == x \in {0, 1}
Next == UNCHANGED x
R == IF x = 0 THEN [a |-> x, b |-> x+1] ELSE [a |-> x+1]
InvRecord == IsABag(R) = (x = 1)
InvValue == ~IsABag(<<R>>)
InvRtFun == IsABag([i \in IF x = 0 THEN {"a"} ELSE {"b"} |-> x]) = (x = 1)
====
