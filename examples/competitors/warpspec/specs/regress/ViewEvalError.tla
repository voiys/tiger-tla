---------------------------- MODULE ViewEvalError ----------------------------
\* Weight is defined on 0..3 only, so evaluating View on a state with x = 4 is
\* TLC's error (exit 75), whether that state is a successor or an initial state;
\* TLC cannot fingerprint Unbounded at all, as Nat is infinite
EXTENDS Naturals

CONSTANT Start

VARIABLES x, steps

Init == x \in Start /\ steps = 0

Next == x < 5 /\ x' = x + 1 /\ steps' = steps + 1

Weight == [i \in 0..3 |-> i * 10]

View == Weight[x]

Unbounded == <<x, Nat>>

Inv == x # 1
=============================================================================
