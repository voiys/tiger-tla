------------------------------ MODULE Odometer ------------------------------
\* Several variables of one quantifier in an action: the first varies
\* fastest, as TLC enumerates them, so <<2, 1>> is found before <<1, 2>>;
\* nested quantifiers keep the outer one outermost.
EXTENDS Naturals
VARIABLE x
Init == x = <<0, 0>>
Next == \E n, m \in {1, 2} : x' = <<n, m>>
Seen == x \notin {<<1, 2>>, <<2, 1>>}
=============================================================================
