------------------------------ MODULE Revision ------------------------------
\* TLCGet("revision"): the TLC release whose answers kripke gives, so that a
\* check of TLC's version holds.
EXTENDS Naturals, TLC
ASSUME TLCGet("revision").timestamp >= 1663391404
VARIABLE x
Init == x = 0 /\ PrintT(TLCGet("revision").tag)
Next == x < 2 /\ x' = x + 1
=============================================================================
