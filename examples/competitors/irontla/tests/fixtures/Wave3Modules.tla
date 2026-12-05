---- MODULE Wave3Modules ----
EXTENDS Naturals, Sequences, Bitwise, Json, CSV, TLCExt, Reals
VARIABLE x
Init == x = 0
Next == x' = IF x < 1 THEN x + 1 ELSE 0
Spec == Init /\ [][Next]_x
Inv ==
  /\ BitwiseAnd(6, 3) = 2
  /\ BitwiseOr(4, 1) = 5
  /\ BitwiseXor(6, 3) = 5
  /\ ShiftLeft(1, 3) = 8
  /\ ShiftRight(8, 2) = 2
  /\ JsonDeserialize(JsonSerialize([a |-> 1, b |-> "hi"])) = [a |-> 1, b |-> "hi"]
  /\ Len(CSVRead(<<"k", "v">>, ",", "tests/fixtures/sample.csv")) = 2
  /\ TLCDefer(x) = x
  /\ x \in Real
====
