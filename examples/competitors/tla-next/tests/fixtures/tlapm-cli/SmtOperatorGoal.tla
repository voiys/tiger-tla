---- MODULE SmtOperatorGoal ----
EXTENDS TLAPS
THEOREM Target == ASSUME NEW F(_), NEW x PROVE F(x) = x
OMITTED
THEOREM T == Target
BY ONLY SMT DEF Target
====
