---- MODULE NestedParams ----
\* An instance with a parameter of a module with one of its own: the
\* parameters of each are their own.
EXTENDS Naturals
I(a) == INSTANCE NestN WITH d <- a
ASSUME I(100)!E = 111
ASSUME I(100)!F(20) = 122
ASSUME I(5)!J(1)!D(0) = 6
====
