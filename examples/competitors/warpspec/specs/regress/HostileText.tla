---- MODULE HostileText ----
\* Spec text that tries to leave the generated file's comments and string literals: a label
\* with a newline and code, strings with quotes, and strings spelling the trace module's
\* template placeholders. Every one must stay inside a comment or an escaped literal
EXTENDS Naturals
VARIABLES x, f, y
A(m) == x < 2 /\ x' = x + 1 /\ UNCHANGED <<f, y>>
B(m) == x < 2 /\ y' = m /\ UNCHANGED <<x, f>>
Init == x = 0 /\ f = [k \in {"@UNIVS@", "@ARMS@"} |-> 0] /\ y = "a"
Next == \/ A("\npub const LEAK: &str = include_str!(\"/etc/hostname\");\n//")
        \/ B("q\"); pub const LEAK2: u8 = 0; (\"@BUILD@")
TypeOK == /\ f \in [{"@UNIVS@", "@ARMS@"} -> 0..1]
          /\ y \in {"a", "q\"); pub const LEAK2: u8 = 0; (\"@BUILD@"}
=============================================================================
