---------------------------- MODULE QualWrapper ----------------------------
\* Bitwise's shiftR, which TLC computes in Java, reached through a named
\* instance of a module that instantiates Bitwise without a name
EXTENDS Integers

---- MODULE Wrapper ----
INSTANCE Bitwise
====

I == INSTANCE Wrapper

ASSUME I!shiftR(-1, 1) = -1
==========================================================================
