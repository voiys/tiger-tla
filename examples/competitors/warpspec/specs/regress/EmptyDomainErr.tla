--------------------------- MODULE EmptyDomainErr ---------------------------
\* An error raised while computing a domain is TLC's even when the domain
\* comes out empty (here a CASE with no true arm, which yields {} in the generator)
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
Bad == CASE x > 5 -> {1}
BadEmpty == CASE x > 5 -> {}

NextExists == \E p \in (CASE 1 > 1 -> {}) : x' = x
NextIn == x < 2 /\ x' \in BadEmpty
NextAll == x < 2 /\ x' = x + 1 /\ \A p \in BadEmpty : x' = x + 1
NextCount == x < 2 /\ x' = x + 1 /\ \E p \in BadEmpty : TRUE
NextFilter == x < 2 /\ \E p \in {q \in Bad : TRUE} : x' = x + 1
NextEnabled == x < 2 /\ ENABLED (\E p \in BadEmpty : x' = p) /\ x' = x + 1

InvExists == \E p \in BadEmpty : TRUE
InvAll == \A p \in Bad : TRUE
InvFilter == {p \in Bad : TRUE} = {}
InvMap == {p + 1 : p \in Bad} = {}
InvFcn == [p \in Bad |-> p] = <<>>
InvChoose == (CHOOSE p \in Bad : TRUE) = 1
=============================================================================
