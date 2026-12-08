---- MODULE ViewTableau ----
\* Under a VIEW of one value, x = 0 stands for its successor x = 1: TLC tests the
\* tableau's state predicates on the successor Next generates, not on the state its view
\* keeps, so Response fails at x = 1, ReachesOne holds there, and ReachesOneError divides by
\* zero there
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Spec == Init /\ [][Next]_x /\ WF_x(Next)
View == 0
Response == [](x = 1 => <>(x = 2))
ReachesOne == <>(x = 1)
ReachesOneError == <>(1 \div (1 - x) = 0)
====
