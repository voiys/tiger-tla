---- MODULE LcpSeq ----
\* LongestCommonPrefix of packed sequences, and SubSeq to the end, whose bound check folds
EXTENDS Naturals, Sequences, SequencesExt
VARIABLES x, log
Init == x = 0 /\ log = <<>>
Next == \/ /\ x < 3
           /\ x' = x + 1
           /\ log' = Append(log, x)
        \/ /\ x > 0
           /\ x' = x - 1
           /\ UNCHANGED log
Short == Len(log) <= 3
Inv == /\ LongestCommonPrefix({log, Append(log, 9)}) = log
       /\ LongestCommonPrefix({log, SubSeq(log, 1, Len(log) - 1)}) = SubSeq(log, 1, Len(log) - 1)
       /\ log = <<>> \/ SubSeq(log, 2, Len(log)) = Tail(log)
====
