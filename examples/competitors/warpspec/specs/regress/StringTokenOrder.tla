---- MODULE StringTokenOrder ----
\* TLC interns the identifier `a` of its TLC module, which it loads with _TLCTrace, before the
\* spec's strings, so "a" comes before "z" though the spec writes "z" first; TLC run with
\* -noTE loads neither and puts "z" first
VARIABLES x, phase
Init == x = "init" /\ phase = FALSE
Step == /\ ~phase
        /\ phase' = TRUE
        /\ x' \in {"z", "a"}
Hold == phase /\ UNCHANGED <<x, phase>>
Next == Step \/ Hold
Inv == x = "init"
====
