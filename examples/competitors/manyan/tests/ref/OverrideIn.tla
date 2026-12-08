---- MODULE OverrideIn ----
\* Definitions of a module overridden for it alone: Limit <- [OverLib]
\* Small is this Small, not OverLib's; Width = [OverLib] 5 a value;
\* Size <- [OverLib] Len an operator of the language. OverLib's own
\* definitions use what overrides them.
EXTENDS Naturals, Sequences
L == INSTANCE OverLib
Small == 3
Triple(x) == 3 * x
ASSUME L!Limit = 3
ASSUME L!Width = 5
ASSUME L!Double(2) = 6
ASSUME L!Size(<<7, 8>>) = 2
ASSUME L!Twice = 9
ASSUME L!Small = 99
====
