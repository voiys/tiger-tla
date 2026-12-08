---- MODULE Locals ----
\* LOCAL definitions are their module's own: LocB's Helper is not LocC's,
\* and neither is this module's, which may define Helper itself. As SANY,
\* LocB's Sum is not LOCAL: the RECURSIVE that declares it is not.
EXTENDS LocB, LocC
I == INSTANCE LocB
Helper == 7
ASSUME FromB = 2
ASSUME FromC = 3
ASSUME I!FromB = 2
ASSUME Helper = 7
ASSUME Sum(3) = 6
====
