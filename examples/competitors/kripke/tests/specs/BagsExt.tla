------------------------------ MODULE BagsExt ------------------------------
\* A stand-in for the CommunityModules' BagsExt, for tests: kripke gives
\* FoldBag natively, as TLC's Java override does.
FoldBag(op(_, _), base, B) == CHOOSE v \in {} : TRUE
=============================================================================
