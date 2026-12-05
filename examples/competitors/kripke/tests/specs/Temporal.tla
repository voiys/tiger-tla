---------------------------- MODULE Temporal ----------------------------
(* Temporal formulas in each form kripke expands, for kripke-eval's tests
   of the expansion (temporal_tests.rs). *)
EXTENDS Naturals

VARIABLE x

Next == x' = (x + 1) % 3

LeadsTo == (x = 0) ~> (x = 2)

EachEventually == \A i \in 1..2 : <>(x = i)

NoneEventually == \E i \in {} : <>(x = i)

ConstantIf == IF TRUE THEN [](x < 3) ELSE <>(x = 1)

ConstantImplies == (1 = 2) => <>(x = 9)

Weak == WF_x(Next)

Strong == SF_x(Next)

Mixed == []<>(x = 0) /\ <>[](x # 1)

Same == <>(x = 2) <=> [](x < 3)

Let == LET Two == x = 2 IN <>Two

Hidden == \EE y : [](y = x)
=========================================================================
