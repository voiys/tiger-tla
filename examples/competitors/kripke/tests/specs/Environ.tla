------------------------------ MODULE Environ ------------------------------
\* IOEnv: the environment variables, by name, as strings.
EXTENDS IOUtils
ASSUME "PATH" \in DOMAIN IOEnv /\ IOEnv.PATH # ""
VARIABLE x
Init == x = 0
Next == UNCHANGED x
=============================================================================
