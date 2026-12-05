---- MODULE ChooseOrder ----
\* TLC orders tuples, sets, records and functions by size before their elements, compares a
\* tuple with a function as two functions, and makes a function on strings the record with
\* those fields; each CHOOSE here picks the value TLC does, and the fold must agree
EXTENDS Naturals, FiniteSets
VARIABLE s
Tup == CHOOSE t \in {<<0, 0>>, <<1>>} : TRUE
Set == CHOOSE E \in SUBSET {1, 2} : 2 \in E
SetSize == CHOOSE E \in {{1, 2}, {3}} : TRUE
Rec == CHOOSE r \in {[a |-> 0, b |-> 0], [z |-> 1]} : TRUE
RecNames == CHOOSE r \in {[a |-> 1, b |-> 0], [a |-> 0, c |-> 0]} : TRUE
FunDom == CHOOSE f \in {[i \in {2, 3} |-> 0], [i \in {5} |-> 0]} : TRUE
FunKey == CHOOSE f \in {[i \in {3} |-> 0], [i \in {2} |-> 9]} : TRUE
TupFun == CHOOSE f \in {<<0, 0>>, [i \in {7} |-> 0]} : TRUE
FunSet == CHOOSE f \in [{"a", "b"} -> {0, 1}] : f["b"] = 1
Init == s = 0
Next == s' = s
Inv == /\ Tup = <<1>>
       /\ Set = {2}
       /\ SetSize = {3}
       /\ Rec = [z |-> 1]
       /\ RecNames = [a |-> 1, b |-> 0]
       /\ FunDom = [i \in {5} |-> 0]
       /\ FunKey = [i \in {2} |-> 9]
       /\ TupFun = [i \in {7} |-> 0]
       /\ FunSet = [a |-> 0, b |-> 1]
       /\ [a |-> 0] = [i \in {"a"} |-> 0]
       /\ Cardinality({[a |-> 0], [i \in {"a"} |-> 0]}) = 1
====
