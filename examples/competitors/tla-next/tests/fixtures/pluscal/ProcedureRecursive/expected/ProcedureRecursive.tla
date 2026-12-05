---- MODULE ProcedureRecursive ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm ProcedureRecursive
variables acc = 1, out = 0;
procedure Fact(n)
begin
  f1: if n <= 1 then
        out := acc;
        return;
      else
        acc := acc * n;
        call Fact(n - 1);
        return;
      end if;
end procedure
procedure Twice(k)
variable left = 2;
begin
  t1: while left > 0 do
        left := left - 1;
        call Fact(k);
  t2:   acc := 1;
      end while;
      return;
end procedure
begin
  main: call Twice(3);
  after: call Fact(2);
         goto done;
  skipped: out := 0;
  done: assert out = 2;
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "aac43873" /\ chksum(tla) = "719d467")
CONSTANT defaultInitValue
VARIABLES pc, acc, out, stack, n, k, left

vars == << pc, acc, out, stack, n, k, left >>

Init == (* Global variables *)
        /\ acc = 1
        /\ out = 0
        (* Procedure Fact *)
        /\ n = defaultInitValue
        (* Procedure Twice *)
        /\ k = defaultInitValue
        /\ left = 2
        /\ stack = << >>
        /\ pc = "main"

f1 == /\ pc = "f1"
      /\ IF n <= 1
            THEN /\ out' = acc
                 /\ pc' = Head(stack).pc
                 /\ n' = Head(stack).n
                 /\ stack' = Tail(stack)
                 /\ acc' = acc
            ELSE /\ acc' = acc * n
                 /\ n' = n - 1
                 /\ pc' = "f1"
                 /\ UNCHANGED << out, stack >>
      /\ UNCHANGED << k, left >>

Fact == f1

t1 == /\ pc = "t1"
      /\ IF left > 0
            THEN /\ left' = left - 1
                 /\ /\ n' = k
                    /\ stack' = << [ procedure |->  "Fact",
                                     pc        |->  "t2",
                                     n         |->  n ] >>
                                 \o stack
                 /\ pc' = "f1"
                 /\ k' = k
            ELSE /\ pc' = Head(stack).pc
                 /\ left' = Head(stack).left
                 /\ k' = Head(stack).k
                 /\ stack' = Tail(stack)
                 /\ n' = n
      /\ UNCHANGED << acc, out >>

t2 == /\ pc = "t2"
      /\ acc' = 1
      /\ pc' = "t1"
      /\ UNCHANGED << out, stack, n, k, left >>

Twice == t1 \/ t2

main == /\ pc = "main"
        /\ /\ k' = 3
           /\ stack' = << [ procedure |->  "Twice",
                            pc        |->  "after",
                            left      |->  left,
                            k         |->  k ] >>
                        \o stack
        /\ left' = 2
        /\ pc' = "t1"
        /\ UNCHANGED << acc, out, n >>

after == /\ pc = "after"
         /\ /\ n' = 2
            /\ stack' = << [ procedure |->  "Fact",
                             pc        |->  "done",
                             n         |->  n ] >>
                         \o stack
         /\ pc' = "f1"
         /\ UNCHANGED << acc, out, k, left >>

skipped == /\ pc = "skipped"
           /\ out' = 0
           /\ pc' = "done"
           /\ UNCHANGED << acc, stack, n, k, left >>

done == /\ pc = "done"
        /\ Assert(out = 2, "Failure of assertion at line 33, column 9.")
        /\ pc' = "Done"
        /\ UNCHANGED << acc, out, stack, n, k, left >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Fact \/ Twice \/ main \/ after \/ skipped \/ done
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
