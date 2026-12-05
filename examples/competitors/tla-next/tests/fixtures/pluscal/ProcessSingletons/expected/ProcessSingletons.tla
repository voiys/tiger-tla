---- MODULE ProcessSingletons ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcessSingletons
variables flag = [i \in {0, 1} |-> FALSE];
process Zero = 0
begin
  z1: flag[0] := TRUE;
  z2: await ~flag[1];
  z3: flag[0] := FALSE;
end process
process One = 1
variable tries = 0;
begin
  o1: flag[1] := TRUE;
  o2: if flag[0] then
        tries := tries + 1;
        flag[1] := FALSE;
        goto o1;
      end if;
  o3: flag[1] := FALSE;
end process
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "4dec481e" /\ chksum(tla) = "20043799")
VARIABLES pc, flag, tries

vars == << pc, flag, tries >>

ProcSet == {0} \cup {1}

Init == (* Global variables *)
        /\ flag = [i \in {0, 1} |-> FALSE]
        (* Process One *)
        /\ tries = 0
        /\ pc = [self \in ProcSet |-> CASE self = 0 -> "z1"
                                        [] self = 1 -> "o1"]

z1 == /\ pc[0] = "z1"
      /\ flag' = [flag EXCEPT ![0] = TRUE]
      /\ pc' = [pc EXCEPT ![0] = "z2"]
      /\ tries' = tries

z2 == /\ pc[0] = "z2"
      /\ ~flag[1]
      /\ pc' = [pc EXCEPT ![0] = "z3"]
      /\ UNCHANGED << flag, tries >>

z3 == /\ pc[0] = "z3"
      /\ flag' = [flag EXCEPT ![0] = FALSE]
      /\ pc' = [pc EXCEPT ![0] = "Done"]
      /\ tries' = tries

Zero == z1 \/ z2 \/ z3

o1 == /\ pc[1] = "o1"
      /\ flag' = [flag EXCEPT ![1] = TRUE]
      /\ pc' = [pc EXCEPT ![1] = "o2"]
      /\ tries' = tries

o2 == /\ pc[1] = "o2"
      /\ IF flag[0]
            THEN /\ tries' = tries + 1
                 /\ flag' = [flag EXCEPT ![1] = FALSE]
                 /\ pc' = [pc EXCEPT ![1] = "o1"]
            ELSE /\ pc' = [pc EXCEPT ![1] = "o3"]
                 /\ UNCHANGED << flag, tries >>

o3 == /\ pc[1] = "o3"
      /\ flag' = [flag EXCEPT ![1] = FALSE]
      /\ pc' = [pc EXCEPT ![1] = "Done"]
      /\ tries' = tries

One == o1 \/ o2 \/ o3

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Zero \/ One
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
