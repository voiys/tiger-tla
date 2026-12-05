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
====
