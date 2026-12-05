---- MODULE StageMemo ----
\* A named operator over the state must not be cached from one Init branch or one primed
\* successor; set equality must compare across universes; Cardinality of an empty product
EXTENDS Naturals, FiniteSets
VARIABLES x, done, a, b
Done == x = 2
Init == /\ x \in 0..2
        /\ done \in {FALSE, Done}
        /\ a = {}
        /\ b = {}
Reset == x = 3 /\ x' = 0 /\ UNCHANGED <<done, a, b>>
Step == /\ x < 3
        /\ x' = x + 1
        /\ done' = done
        /\ a' = IF x = 0 THEN {1} ELSE a
        /\ b' = IF x = 1 THEN {5} ELSE b
Next == Reset \/ Step
NotTwo == ~Done'
Eq == (SUBSET a = SUBSET b) <=> (a = {} /\ b = {})
Card == Cardinality(a \X {}) = 0
TypeOK == /\ x \in 0..3 /\ done \in BOOLEAN
          /\ a \in SUBSET {1, 2} /\ b \in SUBSET {5, 6}
====
