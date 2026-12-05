---------------------------- MODULE FiniteSetsExt ----------------------------
\* A stand-in for the CommunityModules' FiniteSetsExt, for tests: kripke
\* gives these natively, as TLC's Java overrides do.
Quantify(S, P(_)) == CHOOSE v \in {} : TRUE
kSubset(k, S) == CHOOSE v \in {} : TRUE
FoldSet(op(_, _), base, set) == CHOOSE v \in {} : TRUE
=============================================================================
