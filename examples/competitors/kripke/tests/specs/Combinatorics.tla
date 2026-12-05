---------------------------- MODULE Combinatorics ----------------------------
\* A stand-in for the CommunityModules' Combinatorics, for tests: kripke
\* gives choose natively, as TLC's Java override does.
choose(n, k) == CHOOSE v \in {} : TRUE
=============================================================================
