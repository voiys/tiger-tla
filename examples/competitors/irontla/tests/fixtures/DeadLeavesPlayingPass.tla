---- MODULE DeadLeavesPlayingPass ----
VARIABLES sourceAlive, status
vars == <<sourceAlive, status>>
Init == sourceAlive = TRUE /\ status = "playing"
Die == sourceAlive = TRUE /\ sourceAlive' = FALSE /\ status' = status
Stop == sourceAlive = FALSE /\ status = "playing" /\ status' = "stopped" /\ sourceAlive' = sourceAlive
Idle == UNCHANGED vars
Next == Die \/ Stop \/ Idle
Spec == Init /\ [][Next]_vars /\ WF_vars(Stop)
DeadLeavesPlaying == [](~sourceAlive => <>(status /= "playing"))
====
