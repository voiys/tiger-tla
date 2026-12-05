---- MODULE CliRetranslate ----
EXTENDS Naturals, Sequences, TLC

(*
--algorithm MacroP
variables a = 1, b = 2, hist = <<>>;
macro Swap(u, v)
begin
  u := v || v := u;
end macro
macro Record(val)
begin
  hist := Append(hist, val);
end macro
begin
  m1: Swap(a, b);
      Record(a + b);
  m2: Swap(b, a);
  m3: Record(<<a, b>>);
end algorithm
*)
\* BEGIN TRANSLATION (chksum(pcal) = "f914b4f8" /\ chksum(tla) = "9a302874")
VARIABLES pc, a, b, hist

vars == << pc, a, b, hist >>

Init == (* Global variables *)
        /\ a = 1
        /\ b = 2
        /\ hist = <<>>
        /\ pc = "m1"

m1 == /\ pc = "m1"
      /\ /\ a' = b
         /\ b' = a
      /\ hist' = Append(hist, (a' + b'))
      /\ pc' = "m2"

m2 == /\ pc = "m2"
      /\ /\ a' = b
         /\ b' = a
      /\ pc' = "m3"
      /\ hist' = hist

m3 == /\ pc = "m3"
      /\ hist' = Append(hist, (<<a, b>>))
      /\ pc' = "Done"
      /\ UNCHANGED << a, b >>

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == pc = "Done" /\ UNCHANGED vars

Next == m1 \/ m2 \/ m3
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(pc = "Done")

\* END TRANSLATION 

====
