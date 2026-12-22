---- MODULE FairnessContrast ----
EXTENDS Integers
VARIABLES t, done

vars == <<t, done>>

Init == t = 0 /\ done = FALSE

Toggle ==
    /\ ~done
    /\ t' = 1 - t
    /\ UNCHANGED done

Finish ==
    /\ ~done
    /\ t = 1
    /\ done' = TRUE
    /\ UNCHANGED t

Next == Toggle \/ Finish \/ (done /\ UNCHANGED vars)

SpecWf == Init /\ [][Next]_vars /\ WF_vars(Toggle) /\ WF_vars(Finish)
SpecSf == Init /\ [][Next]_vars /\ WF_vars(Toggle) /\ SF_vars(Finish)

EventuallyDone == <>(done = TRUE)
InfOftenToggle == []<>(t = 1)
EventuallyAlwaysDone == <>[](done = TRUE)
====
