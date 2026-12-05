---- MODULE CliWriteAstOldVersion ----
EXTENDS Naturals, Sequences

CONSTANT Workers

(* --algorithm CliWriteAstOldVersion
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
====
