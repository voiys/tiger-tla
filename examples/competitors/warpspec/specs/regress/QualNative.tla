---------------------------- MODULE QualNative ----------------------------
\* TLC computes Bitwise's shiftR in Java, also through a named instance, and
\* the Java differs from the definition for a negative argument
EXTENDS Integers

I == INSTANCE Bitwise

ASSUME I!shiftR(-1, 1) = -1
==========================================================================
