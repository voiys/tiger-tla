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
\* BEGIN TRANSLATION (chksum(pcal) = "e6b39ac0" /\ chksum(tla) = "8ef4888b")
VARIABLES pc, firstVeryLongVariableName, secondVeryLongVariableName, 
          thirdVeryLongVariableName, fourthVeryLongVariableName, 
          fifthVeryLongVariableName, sixthVeryLongVariableName, seventh

(* define statement *)
AVeryLongDefinitionNameForTesting == firstVeryLongVariableName + secondVeryLongVariableName + 1


vars == << pc, firstVeryLongVariableName, secondVeryLongVariableName, 
           thirdVeryLongVariableName, fourthVeryLongVariableName, 
           fifthVeryLongVariableName, sixthVeryLongVariableName, seventh >>

Init == (* Global variables *)
        /\ firstVeryLongVariableName = 0
        /\ secondVeryLongVariableName = 1
        /\ thirdVeryLongVariableName = [i \in 1..3 |-> 0]
        /\ fourthVeryLongVariableName = <<>>
        /\ fifthVeryLongVariableName = {}
        /\ sixthVeryLongVariableName = TRUE
        /\ seventh = [a |-> 1, b |-> <<1, 2, 3>>, c |-> {"alpha", "beta", "gamma", "delta", "epsilon"}]
        /\ pc = "start"

start == /\ pc = "start"
         /\ firstVeryLongVariableName' = firstVeryLongVariableName + secondVeryLongVariableName + thirdVeryLongVariableName[1] + 12345
         /\ thirdVeryLongVariableName' = [thirdVeryLongVariableName EXCEPT ![2] = firstVeryLongVariableName'' + secondVeryLongVariableName * 1000000 + 77777777]
         /\ pc' = "next"
         /\ UNCHANGED << secondVeryLongVariableName, 
                         fourthVeryLongVariableName, fifthVeryLongVariableName, 
                         sixthVeryLongVariableName, seventh >>

next == /\ pc = "next"
        /\ IF firstVeryLongVariableName > secondVeryLongVariableName /\ sixthVeryLongVariableName /\ fifthVeryLongVariableName = {}
              THEN /\ fourthVeryLongVariableName' = Append(fourthVeryLongVariableName, <<firstVeryLongVariableName, secondVeryLongVariableName>>)
                   /\ UNCHANGED << fifthVeryLongVariableName, seventh >>
              ELSE /\ IF secondVeryLongVariableName > 100000
                         THEN /\ fifthVeryLongVariableName' = (fifthVeryLongVariableName \cup {firstVeryLongVariableName, secondVeryLongVariableName})
                              /\ UNCHANGED seventh
                         ELSE /\ seventh' = [seventh EXCEPT !.c = seventh.c \cup {"zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu"}]
                              /\ UNCHANGED fifthVeryLongVariableName
                   /\ UNCHANGED fourthVeryLongVariableName
        /\ pc' = "withs"
        /\ UNCHANGED << firstVeryLongVariableName, secondVeryLongVariableName, 
                        thirdVeryLongVariableName, sixthVeryLongVariableName >>

withs == /\ pc = "withs"
         /\ \E someLongBoundIdentifier \in {firstVeryLongVariableName, secondVeryLongVariableName, 42, 43, 44, 45}:
              secondVeryLongVariableName' = someLongBoundIdentifier + firstVeryLongVariableName + secondVeryLongVariableName
         /\ pc' = "last"
         /\ UNCHANGED << firstVeryLongVariableName, thirdVeryLongVariableName, 
                         fourthVeryLongVariableName, fifthVeryLongVariableName, 
                         sixthVeryLongVariableName, seventh >>

last == /\ pc = "last"
        /\ \/ /\ sixthVeryLongVariableName' = (~sixthVeryLongVariableName /\ firstVeryLongVariableName = secondVeryLongVariableName)
              /\ UNCHANGED thirdVeryLongVariableName
           \/ /\ thirdVeryLongVariableName' = [thirdVeryLongVariableName EXCEPT ![1] = firstVeryLongVariableName + secondVeryLongVariableName]
              /\ UNCHANGED sixthVeryLongVariableName
        /\ Assert(firstVeryLongVariableName >= 0 /\ secondVeryLongVariableName >= 0 /\ AVeryLongDefinitionNameForTesting > 0, 
                  "Failure of assertion at line 34, column 5.")
        /\ pc' = "Done"
        /\ UNCHANGED << firstVeryLongVariableName, secondVeryLongVariableName, 
                        fourthVeryLongVariableName, fifthVeryLongVariableName, 
                        seventh >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == start \/ next \/ withs \/ last
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 
====
