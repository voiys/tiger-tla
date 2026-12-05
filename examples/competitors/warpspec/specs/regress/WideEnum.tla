---- MODULE WideEnum ----
\* an enum of 258 tuples, past any pairwise limit, still raises TLC's error comparing <<1>> with <<"s">>
EXTENDS Naturals
CONSTANT None
VARIABLES x, y
Init == x = None /\ y = None
Next == \/ x' = <<1>> /\ y' = <<"s">>
        \/ x' = <<"s">> /\ y' = <<1>>
        \/ \E i \in 0..255 : x' = <<i>> /\ y' = <<i>>
Inv == x = None \/ x # y \/ x = y
====
