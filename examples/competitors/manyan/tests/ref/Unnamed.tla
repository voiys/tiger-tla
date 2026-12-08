---- MODULE Unnamed ----
\* Instances without a name substituting a constant c each: UnA's c is
\* not UnB's, and neither is this module's c, which UnC takes as it is.
EXTENDS Naturals
CONSTANT c
INSTANCE UnA WITH c <- 1
INSTANCE UnB WITH c <- 2
INSTANCE UnC
ASSUME FromA = 1
ASSUME FromB = 3
ASSUME FromC = 10
ASSUME c = 10
====
