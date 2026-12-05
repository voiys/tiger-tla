---------------------------- MODULE BranchError ----------------------------
\* An evaluation error TLC raises only once an action branch's guards hold:
\* Node(<<>>) for d = {<<>>} needs r = 1 > round, which the ELSE rules out, so
\* the branch is a slot that never fires rather than a refusal. log holds one of
\* a few constant sequences, and \o and encoding it work member by member
EXTENDS Integers, FiniteSets, Sequences
VARIABLES vs, round, log
Node(v) == v[1]
Round(v) == IF v = <<>> THEN 0 ELSE v[2]
Init == vs = {<<>>} /\ round = 0 /\ log = <<>>
Next == IF round = 0
          THEN round' = 1 /\ vs' = vs \cup {<<7, 1>>} /\ log' = <<1>>
          ELSE \E r \in {r \in 1..3 : r > round} :
                 \E d \in SUBSET {v \in vs : Round(v) = r - 1} :
                   /\ {Node(v) : v \in d} # {}
                   /\ round' = r
                   /\ vs' = vs \cup {<<7, r>>}
                   /\ log' = IF Len(log) < 2 THEN log \o <<r>> ELSE <<r>>
TypeOK == log \in {<<>>, <<1>>, <<1, 2>>, <<1, 3>>, <<3>>, <<1, 2, 3>>, <<2>>}
=============================================================================
