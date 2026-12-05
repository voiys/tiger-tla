---- MODULE AnyToString ----
\* Any, ToString, TLCEval, JavaTime, SortSeq and Permutations of nine elements, at startup
\* and on the values of states
EXTENDS Integers, FiniteSets, Sequences, TLC
VARIABLE x
ASSUME 1 \in Any /\ "a" \in Any /\ {1} \in Any
ASSUME Cardinality(Permutations(1 .. 9)) = 362880
ASSUME ToString(JavaTime) # ""
Init == x = 0
Next == x < 2 /\ x' = x + 1
Inv == x \in Any /\ <<x>> \in Any /\ TLCEval(x + 1) > x /\ ToString(x) \in {"0", "1", "2"}
  /\ SortSeq(<<x, 1>>, <) \in {<<0, 1>>, <<1, 1>>, <<1, 2>>}
====
