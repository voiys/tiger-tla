---- MODULE DeadLeavesPlayingFail ----
VARIABLES sourceAlive, status
vars == <<sourceAlive, status>>
Init == sourceAlive = TRUE /\ status = "playing"
Die == sourceAlive = TRUE /\ sourceAlive' = FALSE /\ status' = status
Stop == sourceAlive = FALSE /\ status = "playing" /\ status' = "stopped" /\ sourceAlive' = sourceAlive
Idle == UNCHANGED vars
Next == Die \/ Stop \/ Idle
\* Missing WF_vars(Stop) so status can stay "playing" forever after ~sourceAlive
Spec == Init /\ [][Next]_vars
DeadLeavesPlaying == [](~sourceAlive => <>(status /= "playing"))
====
