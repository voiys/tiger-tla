---------------------------- MODULE MapClash ----------------------------
\* TLC stops on a comparison it cannot make rather than finding the values unequal: a
\* function with a Boolean or a typed model value, a member of a listed set that is no
\* function, a domain of one size whose keys are of another kind, even within a tuple, an
\* EXCEPT key of another kind than a nonempty domain's, values of another kind at one key,
\* also when tested against a listed set or when sorting a set of functions before \E
EXTENDS Naturals
CONSTANT m
VARIABLES f, b
Init == /\ f \in {<<>>, [i \in {0} |-> 1]}
        /\ b \in BOOLEAN
Next == UNCHANGED <<f, b>>
CmpBool == f /= b
CmpModel == f /= m
InInt == f \notin {7}
CmpKeys == f /= [i \in {"a"} |-> 1]
InKeys == f \notin [{"a"} -> Nat]
ExceptKey == f /= <<>> => [f EXCEPT !["a"] = 1] = f
CmpValues == f /= [i \in {0} |-> "a"]
InValues == f \notin [{0} -> {"a"}]
TupleKeys == [i \in IF b THEN {<<0>>} ELSE {} |-> 1] /= [i \in {<<"a">>} |-> 1]
SortValues == \E g \in {[i \in DOMAIN f |-> IF k = 0 THEN 0 ELSE "a"] : k \in {0, 1}} : TRUE
=============================================================================
