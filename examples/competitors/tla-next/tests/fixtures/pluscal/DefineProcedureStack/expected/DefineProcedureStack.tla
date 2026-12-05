---- MODULE DefineProcedureStack ----
EXTENDS Naturals, Sequences, TLC

(* --algorithm DefineProcedureStack
variables x = 0, depth = 0;
define
  Calling == stack # <<>>
  AtTop == pc = "top"
  Twice(n) == 2 * n
end define;

macro bump(v) begin
  x := Twice(v);
end macro;

procedure Rec(n = 0)
variables y = 1;
begin
  r1: if n > 0 then
        depth := depth + 1;
        call Rec(n - 1);
      end if;
  r2: bump(n);
      return;
end procedure;

begin
  top: call Rec(2);
  fin: assert ~Calling /\ x = 0;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "884fe126" /\ chksum(tla) = "1de92e91")
VARIABLES pc, x, depth, stack

(* define statement *)
Calling == stack # <<>>
AtTop == pc = "top"
Twice(n) == 2 * n

VARIABLES n, y

vars == << pc, x, depth, stack, n, y >>

Init == (* Global variables *)
        /\ x = 0
        /\ depth = 0
        (* Procedure Rec *)
        /\ n = 0
        /\ y = 1
        /\ stack = << >>
        /\ pc = "top"

r1 == /\ pc = "r1"
      /\ IF n > 0
            THEN /\ depth' = depth + 1
                 /\ /\ n' = n - 1
                    /\ stack' = << [ procedure |->  "Rec",
                                     pc        |->  "r2",
                                     y         |->  y,
                                     n         |->  n ] >>
                                 \o stack
                 /\ y' = 1
                 /\ pc' = "r1"
            ELSE /\ pc' = "r2"
                 /\ UNCHANGED << depth, stack, n, y >>
      /\ x' = x

r2 == /\ pc = "r2"
      /\ x' = Twice(n)
      /\ pc' = Head(stack).pc
      /\ y' = Head(stack).y
      /\ n' = Head(stack).n
      /\ stack' = Tail(stack)
      /\ depth' = depth

Rec == r1 \/ r2

top == /\ pc = "top"
       /\ /\ n' = 2
          /\ stack' = << [ procedure |->  "Rec",
                           pc        |->  "fin",
                           y         |->  y,
                           n         |->  n ] >>
                       \o stack
       /\ y' = 1
       /\ pc' = "r1"
       /\ UNCHANGED << x, depth >>

fin == /\ pc = "fin"
       /\ Assert(~Calling /\ x = 0, 
                 "Failure of assertion at line 29, column 8.")
       /\ pc' = "Done"
       /\ UNCHANGED << x, depth, stack, n, y >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Rec \/ top \/ fin
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 
====
