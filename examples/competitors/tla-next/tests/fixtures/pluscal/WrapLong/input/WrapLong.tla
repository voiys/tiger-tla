---- MODULE WrapLong ----
EXTENDS Naturals, Sequences, TLC

(* --algorithm WrapLong
variables firstVeryLongVariableName = 0, secondVeryLongVariableName = 1,
          thirdVeryLongVariableName = [i \in 1..3 |-> 0], fourthVeryLongVariableName = <<>>,
          fifthVeryLongVariableName = {}, sixthVeryLongVariableName = TRUE,
          seventh = [a |-> 1, b |-> <<1, 2, 3>>, c |-> {"alpha", "beta", "gamma", "delta", "epsilon"}];
define
  AVeryLongDefinitionNameForTesting == firstVeryLongVariableName + secondVeryLongVariableName + 1
end define;
begin
  start:
    firstVeryLongVariableName := firstVeryLongVariableName + secondVeryLongVariableName + thirdVeryLongVariableName[1] + 12345;
    thirdVeryLongVariableName[2] := firstVeryLongVariableName' + secondVeryLongVariableName * 1000000 + 77777777;
  next:
    if firstVeryLongVariableName > secondVeryLongVariableName /\ sixthVeryLongVariableName /\ fifthVeryLongVariableName = {} then
      fourthVeryLongVariableName := Append(fourthVeryLongVariableName, <<firstVeryLongVariableName, secondVeryLongVariableName>>);
    elsif secondVeryLongVariableName > 100000 then
      fifthVeryLongVariableName := fifthVeryLongVariableName \cup {firstVeryLongVariableName, secondVeryLongVariableName};
    else
      seventh.c := seventh.c \cup {"zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu"};
    end if;
  withs:
    with someLongBoundIdentifier \in {firstVeryLongVariableName, secondVeryLongVariableName, 42, 43, 44, 45} do
      secondVeryLongVariableName := someLongBoundIdentifier + firstVeryLongVariableName + secondVeryLongVariableName;
    end with;
  last:
    either
      sixthVeryLongVariableName := ~sixthVeryLongVariableName /\ firstVeryLongVariableName = secondVeryLongVariableName;
    or
      thirdVeryLongVariableName := [thirdVeryLongVariableName EXCEPT ![1] = firstVeryLongVariableName + secondVeryLongVariableName];
    end either;
    assert firstVeryLongVariableName >= 0 /\ secondVeryLongVariableName >= 0 /\ AVeryLongDefinitionNameForTesting > 0;
end algorithm; *)
====
