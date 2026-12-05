------------------------------- MODULE Strings -------------------------------
(* TLC compares strings by when it first interned their text, not by the   *)
(* text: the identifier apple is interned while the module is parsed,      *)
(* before any string literal's contents, so "apple" is TLC's least string  *)
(* here and CHOOSE picks it.                                               *)
EXTENDS TLC

VARIABLE x

apple == "fruit"

Fruits == {"zebra", "apple", "mango"}

Init == x = CHOOSE f \in Fruits : TRUE

Next == UNCHANGED x

Spec == Init /\ [][Next]_x

ChoseApple == x = "apple"

=============================================================================
