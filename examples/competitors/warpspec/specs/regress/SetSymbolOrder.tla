---- MODULE SetSymbolOrder ----
\* SANY interns its operator symbols before any spec, "-" before "+", so TLC compares
\* <<"-", 0>> with <<"-", 1>> first, which differ, and never reaches <<"+", x>> and
\* <<"+", "s">>, where a string order would stop on them
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == {<<"+", x>>, <<"-", 0>>} # {<<"+", "s">>, <<"-", 1>>}
====
