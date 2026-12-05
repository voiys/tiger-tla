---- MODULE BundledExt ----
\* CommunityModules and TLC's TLCExt, built into the generator: pure TLCExt
\* operators and FiniteSetsExt's Max, with no --lib
EXTENDS Naturals, TLCExt, FiniteSetsExt, SequencesExt
VARIABLE x

Init == x = 0
Next == x < 3 /\ x' = TLCNoOp(x + 1)

Inv == /\ AssertEq(x, x)
       /\ Max({x, 1}) >= 1
       /\ Reverse(<<x, 1>>) = <<1, x>>
====
