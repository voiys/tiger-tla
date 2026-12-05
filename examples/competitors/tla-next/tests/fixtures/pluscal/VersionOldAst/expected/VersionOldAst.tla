---- MODULE VersionOldAst ----
EXTENDS Naturals, Sequences

CONSTANT Workers

(* --algorithm VersionOldAst
variables jobs = <<>>, done = 0;

procedure Submit(job = 0)
variables tries = 0;
begin
  s1: tries := tries + 1;
      jobs := Append(jobs, job);
  s2: return;
end procedure;

process Worker \in Workers
variables mine = 0;
begin
  w1: call Submit(self);
  w2: await jobs # <<>>;
      mine := Head(jobs);
      jobs := Tail(jobs);
  w3: done := done + 1;
end process;

process Monitor = "monitor"
begin
  m1: await done > 0;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "87f7ab13" /\ chksum(tla) = "ba887625")
VARIABLES pc, jobs, done, stack, job, tries, mine

vars == << pc, jobs, done, stack, job, tries, mine >>

ProcSet == (Workers) \cup {"monitor"}

Init == (* Global variables *)
        /\ jobs = <<>>
        /\ done = 0
        (* Procedure Submit *)
        /\ job = [ self \in ProcSet |-> 0]
        /\ tries = [ self \in ProcSet |-> 0]
        (* Process Worker *)
        /\ mine = [self \in Workers |-> 0]
        /\ stack = [self \in ProcSet |-> << >>]
        /\ pc = [self \in ProcSet |-> CASE self \in Workers -> "w1"
                                        [] self = "monitor" -> "m1"]

s1(self) == /\ pc[self] = "s1"
            /\ tries' = [tries EXCEPT ![self] = tries[self] + 1]
            /\ jobs' = Append(jobs, job[self])
            /\ pc' = [pc EXCEPT ![self] = "s2"]
            /\ UNCHANGED << done, stack, job, mine >>

s2(self) == /\ pc[self] = "s2"
            /\ pc' = [pc EXCEPT ![self] = Head(stack[self]).pc]
            /\ tries' = [tries EXCEPT ![self] = Head(stack[self]).tries]
            /\ job' = [job EXCEPT ![self] = Head(stack[self]).job]
            /\ stack' = [stack EXCEPT ![self] = Tail(stack[self])]
            /\ UNCHANGED << jobs, done, mine >>

Submit(self) == s1(self) \/ s2(self)

w1(self) == /\ pc[self] = "w1"
            /\ /\ job' = [job EXCEPT ![self] = self]
               /\ stack' = [stack EXCEPT ![self] = << [ procedure |->  "Submit",
                                                        pc        |->  "w2",
                                                        tries     |->  tries[self],
                                                        job       |->  job[self] ] >>
                                                    \o stack[self]]
            /\ tries' = [tries EXCEPT ![self] = 0]
            /\ pc' = [pc EXCEPT ![self] = "s1"]
            /\ UNCHANGED << jobs, done, mine >>

w2(self) == /\ pc[self] = "w2"
            /\ jobs # <<>>
            /\ mine' = [mine EXCEPT ![self] = Head(jobs)]
            /\ jobs' = Tail(jobs)
            /\ pc' = [pc EXCEPT ![self] = "w3"]
            /\ UNCHANGED << done, stack, job, tries >>

w3(self) == /\ pc[self] = "w3"
            /\ done' = done + 1
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << jobs, stack, job, tries, mine >>

Worker(self) == w1(self) \/ w2(self) \/ w3(self)

m1 == /\ pc["monitor"] = "m1"
      /\ done > 0
      /\ pc' = [pc EXCEPT !["monitor"] = "Done"]
      /\ UNCHANGED << jobs, done, stack, job, tries, mine >>

Monitor == m1

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Monitor
           \/ (\E self \in ProcSet: Submit(self))
           \/ (\E self \in Workers: Worker(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
====
