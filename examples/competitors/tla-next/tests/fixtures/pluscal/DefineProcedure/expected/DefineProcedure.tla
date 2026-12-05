---- MODULE DefineProcedure ----
EXTENDS Naturals, Sequences, TLC

(* --algorithm DefineProcedure
variables queue = <<>>, total = 0;
define
  Empty == queue = <<>>
  Size == Len(queue)
  Bounded == Size <= 3
end define;

procedure Push(item = 0)
variables old = 0;
begin
  push1: await Size < 3;
         old := Size;
         queue := Append(queue, item);
  push2: assert Size = old + 1;
         return;
end procedure;

procedure Pop()
begin
  pop1: await ~Empty;
        total := total + Head(queue);
        queue := Tail(queue);
        return;
end procedure;

begin
  main1: call Push(1);
  main2: call Push(2);
  main3: call Pop();
  main4: assert Bounded /\ total = 1;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "a84d9130" /\ chksum(tla) = "5e36e433")
VARIABLES pc, queue, total, stack

(* define statement *)
Empty == queue = <<>>
Size == Len(queue)
Bounded == Size <= 3

VARIABLES item, old

vars == << pc, queue, total, stack, item, old >>

Init == (* Global variables *)
        /\ queue = <<>>
        /\ total = 0
        (* Procedure Push *)
        /\ item = 0
        /\ old = 0
        /\ stack = << >>
        /\ pc = "main1"

push1 == /\ pc = "push1"
         /\ Size < 3
         /\ old' = Size
         /\ queue' = Append(queue, item)
         /\ pc' = "push2"
         /\ UNCHANGED << total, stack, item >>

push2 == /\ pc = "push2"
         /\ Assert(Size = old + 1, 
                   "Failure of assertion at line 18, column 10.")
         /\ pc' = Head(stack).pc
         /\ old' = Head(stack).old
         /\ item' = Head(stack).item
         /\ stack' = Tail(stack)
         /\ UNCHANGED << queue, total >>

Push == push1 \/ push2

pop1 == /\ pc = "pop1"
        /\ ~Empty
        /\ total' = total + Head(queue)
        /\ queue' = Tail(queue)
        /\ pc' = Head(stack).pc
        /\ stack' = Tail(stack)
        /\ UNCHANGED << item, old >>

Pop == pop1

main1 == /\ pc = "main1"
         /\ /\ item' = 1
            /\ stack' = << [ procedure |->  "Push",
                             pc        |->  "main2",
                             old       |->  old,
                             item      |->  item ] >>
                         \o stack
         /\ old' = 0
         /\ pc' = "push1"
         /\ UNCHANGED << queue, total >>

main2 == /\ pc = "main2"
         /\ /\ item' = 2
            /\ stack' = << [ procedure |->  "Push",
                             pc        |->  "main3",
                             old       |->  old,
                             item      |->  item ] >>
                         \o stack
         /\ old' = 0
         /\ pc' = "push1"
         /\ UNCHANGED << queue, total >>

main3 == /\ pc = "main3"
         /\ stack' = << [ procedure |->  "Pop",
                          pc        |->  "main4" ] >>
                      \o stack
         /\ pc' = "pop1"
         /\ UNCHANGED << queue, total, item, old >>

main4 == /\ pc = "main4"
         /\ Assert(Bounded /\ total = 1, 
                   "Failure of assertion at line 34, column 10.")
         /\ pc' = "Done"
         /\ UNCHANGED << queue, total, stack, item, old >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == Push \/ Pop \/ main1 \/ main2 \/ main3 \/ main4
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 
====
