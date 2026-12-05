---- MODULE SetSymbolOrderStop ----
\* SANY interns "[" before "+", so TLC compares <<"[", x>> with <<"[", "s">> first, which
\* stops it, though "+" comes before "[" among characters
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {<<"[", x>>, <<"+", 0>>} # {<<"[", "s">>, <<"+", 1>>}
====
