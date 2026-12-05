---- MODULE DefineProcedureProcesses ----
EXTENDS Naturals, Sequences, TLC

CONSTANT N

(* --algorithm DefineProcedureProcesses {
  variables buffer = <<>>, produced = 0;
  define {
    Full == Len(buffer) >= 2
    Free(n) == 2 - Len(buffer) >= n
  }
  procedure put(v) {
    p1: await ~Full /\ Free(1);
        buffer := Append(buffer, v);
        produced := produced + 1;
    p2: return;
  }
  procedure take()
    variable got = 0; {
    t1: await buffer # <<>>;
        got := Head(buffer);
    t2: buffer := Tail(buffer);
        return;
  }
  process (Producer \in 1..N) {
    a: call put(self);
    b: skip;
  }
  process (Consumer = 0) {
    c: while (TRUE) {
         call take();
       }
  }
} *)
\* BEGIN TRANSLATION (chksum(pcal) = "44fecdbe" /\ chksum(tla) = "7c5989f8")
CONSTANT defaultInitValue
VARIABLES pc, buffer, produced, stack

(* define statement *)
Full == Len(buffer) >= 2
Free(n) == 2 - Len(buffer) >= n

VARIABLES v, got

vars == << pc, buffer, produced, stack, v, got >>

ProcSet == (1..N) \cup {0}

Init == (* Global variables *)
        /\ buffer = <<>>
        /\ produced = 0
        (* Procedure put *)
        /\ v = [ self \in ProcSet |-> defaultInitValue]
        (* Procedure take *)
        /\ got = [ self \in ProcSet |-> 0]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in 1..N -> "a"
                                        [] self = 0 -> "c"]

p1(self) == /\ pc[self] = "p1"
            /\ ~Full /\ Free(1)
            /\ buffer' = Append(buffer, v[self])
            /\ produced' = produced + 1
            /\ pc' = [pc EXCEPT ![self] = "p2"]
            /\ UNCHANGED << stack, v, got >>

p2(self) == /\ pc[self] = "p2"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ v' = [v EXCEPT ![self] = Head(stack[self]).v]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << buffer, produced, got >>

put(self) == p1(self) \/ p2(self)

t1(self) == /\ pc[self] = "t1"
            /\ buffer # <<>>
            /\ got' = [got EXCEPT ![self] = Head(buffer)]
            /\ pc' = [pc EXCEPT ![self] = "t2"]
            /\ UNCHANGED << buffer, produced, stack, v >>

t2(self) == /\ pc[self] = "t2"
            /\ buffer' = Tail(buffer)
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ got' = [got EXCEPT ![self] = Head(stack[self]).got]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << produced, v >>

take(self) == t1(self) \/ t2(self)

a(self) == /\ pc[self] = "a"
           /\ /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "put",
                                                       pc        |->  "b",
                                                       v         |->  v[self] ] >>
                                                   \o stack[self]]
              /\ v' = [v EXCEPT ![self] = self]
           /\ pc' = [pc EXCEPT ![self] = "p1"]
           /\ UNCHANGED << buffer, produced, got >>

b(self) == /\ pc[self] = "b"
           /\ TRUE
           /\ pc' = [pc EXCEPT ![self] = "Done"]
           /\ UNCHANGED << buffer, produced, stack, v, got >>

Producer(self) == a(self) \/ b(self)

c == /\ pc[0] = "c"
     /\ stack' = [stack EXCEPT ![0] = << [ procedure |->  "take",
                                           pc        |->  "c",
                                           got       |->  got[0] ] >>
                                       \o stack[0]]
     /\ got' = [got EXCEPT ![0] = 0]
     /\ pc' = [pc EXCEPT ![0] = "t1"]
     /\ UNCHANGED << buffer, produced, v >>

Consumer == c

Next == Consumer
           \/ (\E self \in ProcSet: put(self) \/ take(self))
           \/ (\E self \in 1..N: Producer(self))

Spec == Init /\ [][Next]_vars

\* END TRANSLATION 
====
