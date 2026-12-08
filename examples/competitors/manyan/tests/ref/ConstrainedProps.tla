---- MODULE ConstrainedProps ----
\* TLC checks []P at the states outside the constraints it finds, and
\* [][A]_v on the steps to them: Below fails only at x = 5, outside
\* Small, and NoFour only on the step 2 -> 4, outside NoJumpFrom2.
EXTENDS Naturals
VARIABLE x
Init == x \in {0, 1, 7}
Next == x' = x + 2
Spec == Init /\ [][Next]_x
Small == x < 5
NoJumpFrom2 == ~(x = 2 /\ x' = 4)
Below == [](x # 5)
NoFour == [][x' # 4]_x
Never6 == [](x # 6)
====
