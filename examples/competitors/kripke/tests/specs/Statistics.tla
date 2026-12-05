------------------------------ MODULE Statistics ------------------------------
\* A stand-in for the CommunityModules' Statistics, for tests: kripke gives
\* ChiSquare natively, as TLC's Java override does.
ChiSquare(expected, actual, alpha) == CHOOSE v \in {} : TRUE
=============================================================================
