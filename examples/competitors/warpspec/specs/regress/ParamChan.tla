---- MODULE ParamChan ----
\* A bounded channel counter, which ParamStateLive instantiates once per channel
EXTENDS Naturals
CONSTANT Max
VARIABLE ch
Init == ch = 0
Send == ch < Max /\ ch' = ch + 1
Recv == ch > 0 /\ ch' = ch - 1
Idle == UNCHANGED ch
====
