------------------------------ MODULE IOUtils ------------------------------
\* A stand-in for the CommunityModules' IOUtils, for tests: kripke gives
\* IOEnv and atoi natively, as TLC does, by module and name.
IOEnv == CHOOSE r \in [STRING -> STRING] : TRUE
atoi(str) == CHOOSE v \in {} : TRUE
=============================================================================
