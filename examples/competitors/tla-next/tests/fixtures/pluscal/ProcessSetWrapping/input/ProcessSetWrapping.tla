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
====
