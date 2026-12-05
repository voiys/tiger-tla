---- MODULE AutoLabelProcedures ----
EXTENDS Naturals, TLC

(* --algorithm AutoLabelProcedures
variables count = 0, flag = FALSE;

procedure Inc(by = 1)
begin
  count := count + by;
  if count > 2 then
    flag := TRUE;
  end if;
  return;
end procedure;

procedure Reset()
begin
  count := 0;
  return;
end procedure;

process Worker \in 1..2
begin
  call Inc(self);
  await flag;
  call Reset();
end process;

process Watcher = 0
begin
  while ~flag do
    skip;
  end while;
  count := count + 10;
end process;
end algorithm; *)
====
