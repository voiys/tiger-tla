------------------------------- MODULE EWD840 -------------------------------
EXTENDS Naturals

CONSTANT N

VARIABLES active, color, tpos, tcolor

Nodes == 0..(N - 1)
Color == {"white", "black"}

TypeOK == /\ active \in [Nodes -> BOOLEAN]
          /\ color \in [Nodes -> Color]
          /\ tpos \in Nodes
          /\ tcolor \in Color

Init == /\ active \in [Nodes -> BOOLEAN]
        /\ color \in [Nodes -> Color]
        /\ tpos = 0
        /\ tcolor = "black"

InitiateProbe ==
  /\ tpos = 0
  /\ tcolor = "black" \/ color[0] = "black"
  /\ tpos' = N - 1
  /\ tcolor' = "white"
  /\ color' = [color EXCEPT ![0] = "white"]
  /\ UNCHANGED active

PassToken(i) ==
  /\ tpos = i
  /\ ~active[i]
  /\ tpos' = i - 1
  /\ tcolor' = IF color[i] = "black" THEN "black" ELSE tcolor
  /\ color' = [color EXCEPT ![i] = "white"]
  /\ UNCHANGED active

System == InitiateProbe \/ \E i \in Nodes \ {0} : PassToken(i)

SendMsg(i) ==
  /\ active[i]
  /\ \E j \in Nodes \ {i} :
       /\ active' = [active EXCEPT ![j] = TRUE]
       /\ color' = [color EXCEPT ![i] = IF j > i THEN "black" ELSE @]
  /\ UNCHANGED <<tpos, tcolor>>

Deactivate(i) ==
  /\ active[i]
  /\ active' = [active EXCEPT ![i] = FALSE]
  /\ UNCHANGED <<color, tpos, tcolor>>

Environment == \E i \in Nodes : SendMsg(i) \/ Deactivate(i)

Next == System \/ Environment

TerminationDetected == tpos = 0 /\ tcolor = "white" /\ color[0] = "white" /\ ~active[0]
Terminated == \A i \in Nodes : ~active[i]
TerminationDetection == TerminationDetected => Terminated

Inv ==
  \/ \A i \in Nodes : tpos < i => ~active[i]
  \/ \E j \in 0..tpos : color[j] = "black"
  \/ tcolor = "black"
=============================================================================
