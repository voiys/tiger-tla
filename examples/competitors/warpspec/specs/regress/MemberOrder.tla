---- MODULE MemberOrder ----
\* An \E over a 257-member runtime set whose body forks: TLC tries A then B at each member
\* before the next, so B at member 1 gives y = 1 before A at member 2 gives y = 2. Under the
\* VIEW the first is the view's state, and Unmoved fails first on it
EXTENDS Integers
VARIABLES s, y
Init == s = 1..257 /\ y = 0
A(i) == i = 2 /\ y' = 2
B(i) == i = 1 /\ y' = 1
Next == \E i \in s : (A(i) \/ B(i)) /\ UNCHANGED s
TypeOK == s \subseteq 1..257 /\ y \in 0..2
Inv == y # 2
Unmoved == y = 0
V == IF y = 0 THEN 0 ELSE 1
====
