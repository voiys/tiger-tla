---- MODULE ProcessSetWrapping ----
EXTENDS Naturals

(* --algorithm ProcessSetWrapping {
    variable x = 0;
    process (Worker \in {1, 2}
                        \cup {3, 4}) {
        receiveTask: x := x + 1;
        completeTask: skip;
        awaitNextTask: skip
    }
    process (Watcher \in {5, 6}
                         \cup {7, 8}) {
        watch: skip
    }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "f414c2f7" /\ chksum(tla) = "fb84c50a")
VARIABLES pc, x

vars == << pc, x >>

ProcSet == ({1, 2}
            \cup {3, 4}) \cup ({5, 6}
                               \cup {7, 8})

Init == (* Global variables *)
        /\ x = 0
        /\ pc = [self \in ProcSet |-> CASE self \in {1, 2}
                                                    \cup {3, 4} -> "receiveTask"
                                        [] self \in {5, 6}
                                                    \cup {7, 8} -> "watch"]

receiveTask(self) == /\ pc[self] = "receiveTask"
                     /\ x' = x + 1
                     /\ pc' = [pc EXCEPT ![self] = "completeTask"]

completeTask(self) == /\ pc[self] = "completeTask"
                      /\ TRUE
                      /\ pc' = [pc EXCEPT ![self] = "awaitNextTask"]
                      /\ x' = x

awaitNextTask(self) == /\ pc[self] = "awaitNextTask"
                       /\ TRUE
                       /\ pc' = [pc EXCEPT ![self] = "Done"]
                       /\ x' = x

Worker(self) == receiveTask(self) \/ completeTask(self)
                   \/ awaitNextTask(self)

watch(self) == /\ pc[self] = "watch"
               /\ TRUE
               /\ pc' = [pc EXCEPT ![self] = "Done"]
               /\ x' = x

Watcher(self) == watch(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in {1, 2}
                     \cup {3, 4}: Worker(self))
           \/ (\E self \in {5, 6}
                           \cup {7, 8}: Watcher(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
