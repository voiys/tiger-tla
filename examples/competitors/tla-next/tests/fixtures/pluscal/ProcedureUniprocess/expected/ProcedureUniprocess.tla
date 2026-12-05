---- MODULE ProcedureUniprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureUniprocess
variables result = 0;
procedure Add(a, b = 1)
variables tmp = 0;
begin
  add1: tmp := a + b;
  add2: result := tmp;
        return;
end procedure
begin
  m1: call Add(1, 2);
  m2: call Add(result, result);
  m3: assert result = 6;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "cbcc4486" /\ chksum(tla) = "ebb41bdb")
CONSTANT defaultInitValue
VARIABLES pc, result, stack, a, b, tmp

vars == << pc, result, stack, a, b, tmp >>

Init == (* Global variables *)
        /\ result = 0
        (* Procedure Add *)
        /\ a = defaultInitValue
        /\ b = 1
        /\ tmp = 0
        /\ stack = << >>
        /\ pc = "m1"

add1 == /\ pc = "add1"
        /\ tmp' = a + b
        /\ pc' = "add2"
        /\ UNCHANGED << result, stack, a, b >>

add2 == /\ pc = "add2"
        /\ result' = tmp
        /\ pc' = Head(stack).pc
        /\ tmp' = Head(stack).tmp
        /\ a' = Head(stack).a
        /\ b' = Head(stack).b
        /\ stack' = Tail(stack)

Add == add1 \/ add2

m1 == /\ pc = "m1"
      /\ /\ a' = 1
         /\ b' = 2
         /\ stack' = << [ procedure |->  "Add",
                          pc        |->  "m2",
                          tmp       |->  tmp,
                          a         |->  a,
                          b         |->  b ] >>
                      \o stack
      /\ tmp' = 0
      /\ pc' = "add1"
      /\ UNCHANGED result

m2 == /\ pc = "m2"
      /\ /\ a' = result
         /\ b' = result
         /\ stack' = << [ procedure |->  "Add",
                          pc        |->  "m3",
                          tmp       |->  tmp,
                          a         |->  a,
                          b         |->  b ] >>
                      \o stack
      /\ tmp' = 0
      /\ pc' = "add1"
      /\ UNCHANGED result

m3 == /\ pc = "m3"
      /\ Assert(result = 6, "Failure of assertion at line 17, column 7.")
      /\ pc' = "Done"
      /\ UNCHANGED << result, stack, a, b, tmp >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Add \/ m1 \/ m2 \/ m3
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
