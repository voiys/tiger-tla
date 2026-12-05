------------------------------ MODULE Functions ------------------------------
\* A stand-in for the CommunityModules' Functions, for tests: kripke gives
\* these natively, as TLC's Java overrides do.
IsInjective(f) == CHOOSE v \in {} : TRUE
AntiFunction(f) == CHOOSE v \in {} : TRUE
FoldFunction(op(_, _), base, fun) == CHOOSE v \in {} : TRUE
FoldFunctionOnSet(op(_, _), base, fun, indices) == CHOOSE v \in {} : TRUE
=============================================================================
