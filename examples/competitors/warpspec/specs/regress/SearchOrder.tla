----------------------------- MODULE SearchOrder -----------------------------
\* TLC evaluates CASE, CHOOSE, ENABLED, \E, \A and x' \in S in a fixed order and
\* stops at the first arm, element or branch that decides them, so an error past
\* that point is never raised; an error before it is
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1

\* ENABLED under a false IF condition is never evaluated
InvEnabledIf == IF x < 5 THEN TRUE ELSE ENABLED (x' = <<1>>[2])
\* a primeless disjunct witnesses before the next one fails
InvPrimeless == ENABLED (TRUE \/ <<TRUE>>[x + 5])
\* the first branch witnesses before the second's domain fails
InvBranchDomain == ENABLED (x' = 1 \/ (\E i \in 1..(<<1>>[2]) : x' = i))
\* TLC orders sets by size first, so {2} witnesses before {1, 2} is tried
InvSetOrder == ENABLED (\E s \in {{1, 2}, {2}} : x' = 1 /\ IF s = {2} THEN TRUE ELSE <<TRUE>>[x + 5])
\* CHOOSE takes 1 before the second element's body fails
InvChooseFirst == (CHOOSE i \in {1, 2} : IF i = 1 THEN x < 5 ELSE <<TRUE, TRUE>>[i + x + 1]) = 1
\* CHOOSE with no element is never reached
InvChooseDead == IF x < 5 THEN TRUE ELSE CHOOSE i \in {1} : FALSE
\* CHOOSE takes the first element in TLC's order
InvChooseSets == (CHOOSE s \in {{1, 2}, {3}} : TRUE) = {3}
InvChooseSeqs == (CHOOSE s \in {<<1, 1>>, <<2>>} : TRUE) = <<2>>
\* a true CASE condition stops before a later one fails
InvCaseFirst == CASE TRUE -> TRUE [] <<TRUE>>[2] -> TRUE
InvCaseOther == CASE x < 5 -> TRUE [] <<TRUE>>[2] -> TRUE [] OTHER -> 1
\* a false conjunct stops before a later one fails
InvLaterAnd == ~(x > 10 /\ <<TRUE>>[2])

\* TLC varies the first of several bounds fastest, so a = 1, b = 0 comes first
InvMultiBound == \E a, b \in 0..1 : IF a = 1 /\ b = 0 THEN TRUE ELSE IF a = 0 /\ b = 1 THEN <<TRUE>>[x + 5] ELSE FALSE
InvMultiWitness == ENABLED (\E a, b \in 0..1 : x' = 1 /\ IF a = 1 /\ b = 0 THEN TRUE ELSE IF a = 0 /\ b = 1 THEN <<TRUE>>[x + 5] ELSE FALSE)
\* an action-level \A takes its first instance, then the rest last first: {2}, {1, 2}, {3}
InvForallOrder == ~ENABLED (\A s \in {{1, 2}, {2}, {3}} : x' = 1 /\ IF s = {2} THEN TRUE ELSE IF s = {1, 2} THEN FALSE ELSE <<TRUE>>[x + 5])
\* x' \in S searches S in TLC's order
InvWitnessIn == ENABLED (x' \in {{1, 2}, {2}} /\ (IF x' = {2} THEN TRUE ELSE <<TRUE>>[x + 5]))
\* SUBSET in TLC's order, smaller sets first
InvChooseSubset == (CHOOSE s \in SUBSET (1..9) : s /= {} /\ s /= {1}) = {2}
\* the failure in the dead disjunct is not the one raised under the false IF condition
Fail == Assert(FALSE, "bad")
InvMergedFail == ENABLED ((IF x = 7 THEN Fail ELSE TRUE) = TRUE /\ (TRUE \/ Fail) /\ x' = 1)
\* the domain that is no set is never reached
InvBadDomain == ENABLED (x' = 1 \/ (\E i \in 123 : x' = i))
InvInBadAfter == ENABLED (x' = 0 \/ x' \in 3)
\* a runtime domain's first member comes first: 2 when x = 2, false before 3 fails
InvForallRuntime == ~ENABLED (\A i \in (IF x = 2 THEN {2, 3} ELSE {1, 2}) : x' = 2 /\ (IF i = 2 THEN FALSE ELSE IF i = 3 THEN <<TRUE>>[x + 5] ELSE TRUE))
\* the instances of a primeless \A over a runtime domain are tests, no fork each
InvForallTests == ENABLED (\A i \in (IF x = 5 THEN 1..12 ELSE {1}) : IF i = 2 THEN <<TRUE>>[x] ELSE TRUE)
\* x' \in a lazy union takes its left operand first
InvLazyUnion == ENABLED (x' \in ({<<1, 1, 1>>} \cup ((2..2) \X (2..2))) /\ (IF x' = <<1, 1, 1>> THEN TRUE ELSE <<TRUE>>[x + 5]))

\* a CASE condition after the false ones fails
InvCaseFails == CASE x > 10 -> TRUE [] <<TRUE>>[2] -> TRUE
\* {2} comes first in TLC's order, so its failure comes before {1, 2} witnesses
InvSetOrderFails == ENABLED (\E s \in {{1, 2}, {2}} : x' = 1 /\ IF s = {1, 2} THEN TRUE ELSE <<TRUE>>[x + 5])

\* the \A reaches {1, 2} before {3} is false
InvForallFails == ~ENABLED (\A s \in {{1, 2}, {2}, {3}} : x' = 1 /\ IF s = {2} THEN TRUE ELSE IF s = {3} THEN FALSE ELSE <<TRUE>>[x + 5])
\* => walks its consequent as an action, so the false conjunct after it reaches the
\* second disjunct
InvImpliesFails == ~ENABLED ((TRUE => (TRUE \/ <<TRUE>>[x + 5])) /\ FALSE)
\* a union of two sets written out is one set, searched in sorted order, {3} first
InvUnionFails == ENABLED (x' \in ({{1, 2}} \cup {{3}}) /\ (IF x' = {1, 2} THEN TRUE ELSE <<TRUE>>[x + 5]))
\* TLC computes every bound's domain, even after an empty one
InvEmptyBound == ~(\E a \in {}, b \in (IF x = 0 THEN <<{}>>[2] ELSE {}) : TRUE)

\* liveness: ENABLED in a temporal formula
LiveWitness == <>ENABLED (x' = 1 \/ x' = <<1>>[2])
LiveForallRuntime == <>~ENABLED (\A i \in (IF x = 2 THEN {2, 3} ELSE {1, 2}) : x' = 2 /\ (IF i = 2 THEN FALSE ELSE IF i = 3 THEN <<TRUE>>[x + 5] ELSE TRUE))
LiveFails == <>ENABLED (x' = <<1>>[x + 5] \/ x' = 1)

\* Init walks Q of P => Q as an action, so both disjuncts yield x = 0, which TLC counts
\* once, as it counts distinct initial states generated
InitDup == x = 0 /\ (TRUE => (TRUE \/ TRUE))
\* a successor's \A takes its first instance, then the rest last first: 3 is false
\* before 2 fails
NextForall == Next \/ (\A i \in {1, 2, 3} : x' = x /\ (IF i = 3 THEN FALSE ELSE IF i = 2 THEN <<TRUE>>[x + 5] ELSE TRUE))
=============================================================================
