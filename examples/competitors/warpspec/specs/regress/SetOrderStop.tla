---- MODULE SetOrderStop ----
\* TLC compares two sets of one size element by element in its order: the first pair,
\* <<0, 0>> and <<0, "s">>, stops it, though <<1, 0>> and <<0, "s">> would differ
VARIABLE s
Init == s = {<<0, 0>>, <<1, 0>>}
Next == UNCHANGED s
Inv == s # {<<0, "s">>, <<1, "s">>}
====
