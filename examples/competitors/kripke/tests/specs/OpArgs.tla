---------------------------- MODULE OpArgs ----------------------------
\* Built-in operators passed as operator arguments, as Util.tla of
\* tlaplus/Examples' KeyValueStore passes \intersect.
EXTENDS Naturals

VARIABLE x

Reduce(op(_, _), set, base) ==
  LET iter[s \in SUBSET set] ==
        IF s = {} THEN base
        ELSE LET y == CHOOSE y \in s : TRUE
             IN  op(y, iter[s \ {y}])
  IN  iter[set]

Common(sets) == Reduce(\intersect, sets, UNION sets)
All(set) == Reduce(\cup, {{v} : v \in set}, {})

Init == x = 0
Next == x' = (x + 1) % 3
Spec == Init /\ [][Next]_x

Shared == Common({{x, 1, 2}, {x, 2, 3}}) = {x, 2}
Joined == All({x, 5}) = {x, 5}
======================================================================
