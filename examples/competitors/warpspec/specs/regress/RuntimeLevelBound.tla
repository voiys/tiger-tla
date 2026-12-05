---- MODULE RuntimeLevelBound ----
\* EWD998ChanID_shiviz's way to bound an unbounded spec: TLCGet("level") in an INVARIANT
\* (RuntimeLevelBound.cfg) or a CONSTRAINT (RuntimeLevelBoundCon.cfg)
EXTENDS Naturals, TLC
CONSTANT N
VARIABLES tok, round
Init == tok = 0 /\ round = 0
Next == /\ tok' = (tok + 1) % N
        /\ round' = IF tok = N - 1 THEN round + 1 ELSE round
Inv == TLCGet("level") < 8
Con == TLCGet("level") < 8
====
