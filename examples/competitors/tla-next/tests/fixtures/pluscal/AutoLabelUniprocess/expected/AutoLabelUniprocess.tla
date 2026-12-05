---- MODULE AutoLabelUniprocess ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm AutoLabelUniprocess
variables x = 0, y = 0;
procedure Inc()
begin
  x := x + 1;
  return;
end procedure
begin
  while x < 2 do
    call Inc();
    y := y + 1;
  end while;
  x := 0;
  x := 1;
  if y = 2 then
    goto Done;
  end if;
  y := 0;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "4dcbe145" /\ chksum(tla) = "1186b327")
VARIABLES pc, x, y, stack

vars == << pc, x, y, stack >>

Init == (* Global variables *)
        /\ x = 0
        /\ y = 0
        /\ stack = << >>
        /\ pc = "Lbl_2"

Lbl_1 == /\ pc = "Lbl_1"
         /\ x' = x + 1
         /\ pc' = Head(stack).pc
         /\ stack' = Tail(stack)
         /\ y' = y

Inc == Lbl_1

Lbl_2 == /\ pc = "Lbl_2"
         /\ IF x < 2
               THEN /\ stack' = << [ procedure |->  "Inc",
                                     pc        |->  "Lbl_3" ] >>
                                 \o stack
                    /\ pc' = "Lbl_1"
                    /\ x' = x
               ELSE /\ x' = 0
                    /\ pc' = "Lbl_4"
                    /\ stack' = stack
         /\ y' = y

Lbl_3 == /\ pc = "Lbl_3"
         /\ y' = y + 1
         /\ pc' = "Lbl_2"
         /\ UNCHANGED << x, stack >>

Lbl_4 == /\ pc = "Lbl_4"
         /\ x' = 1
         /\ IF y = 2
               THEN /\ pc' = "Done"
               ELSE /\ pc' = "Lbl_5"
         /\ UNCHANGED << y, stack >>

Lbl_5 == /\ pc = "Lbl_5"
         /\ y' = 0
         /\ pc' = "Done"
         /\ UNCHANGED << x, stack >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Inc \/ Lbl_2 \/ Lbl_3 \/ Lbl_4 \/ Lbl_5
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
