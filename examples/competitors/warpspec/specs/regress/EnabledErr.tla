----------------------------- MODULE EnabledErr -----------------------------
\* An error inside ENABLED is TLC's evaluation error when its search reaches it
\* before any witness of the action, and never a FALSE
EXTENDS Naturals
VARIABLE step
Init == step = 0
Next == step < 2 /\ step' = step + 1

\* at step = 0 the index is out of bounds
InvIndex == ENABLED (<<TRUE, FALSE>>[step])
\* the error comes before the false guard
InvBeforeGuard == ENABLED (<<TRUE>>[step] /\ step > 5)
\* the first disjunct fails before the second witnesses
InvFirst == ENABLED (<<TRUE>>[step] \/ step' = 1)
\* after an assignment, under a negation
InvAssigned == ~ENABLED (step' = 1 /\ <<TRUE>>[step])
\* the first element of the \E fails before the second witnesses
InvOrder == ENABLED (\E i \in {1, 2} : <<TRUE>>[i + step - 1] /\ step' = i)
\* in an action's guard
NextEnabled == ENABLED (<<TRUE, FALSE>>[step]) /\ step < 2 /\ step' = step + 1

\* never reached: an earlier branch witnesses, or an earlier guard is false
InvWitnessFirst == ENABLED (step' = 1 \/ <<TRUE>>[step])
InvExistsFirst == ENABLED (\E i \in {1, 2} : step' = <<1>>[i])
InvGuardFirst == ~ENABLED (step > 5 /\ <<TRUE>>[step])
InvIf == ENABLED (IF step = 0 THEN TRUE ELSE <<TRUE, TRUE>>[step])
=============================================================================
