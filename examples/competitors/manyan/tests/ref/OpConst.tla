---- MODULE OpConst ----
\* Operators a constant declares, _++_, Plus(_, _) and PLen(_), given in
\* the configuration a definition, an operator of the language and one of
\* a standard module.
EXTENDS Naturals, Sequences
CONSTANT _++_, Plus(_, _), PLen(_)
VARIABLE x
PlusPlus(a, b) == a + b + 1
-. a == a + 100
Init == x = <<1 ++ 2, Plus(1, 2), -1, PLen(<<7, 8>>)>>
Next == UNCHANGED x
Inv == x = <<4, 3, 101, 2>>
====
