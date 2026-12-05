---- MODULE ProcessTwoSets ----
EXTENDS Naturals, Sequences, TLC
CONSTANT Senders, Receivers

(*
--algorithm ProcessTwoSets {
  variables msgs = {}, acks = {};
  process (Sender \in Senders)
    variables sent = FALSE;
  {
    s1: msgs := msgs \cup {self}; sent := TRUE;
    s2: await self \in acks
  }
  process (Receiver \in Receivers)
    variables seen = {}, m;
  {
    r1: while (seen /= Senders) {
          with (x \in msgs \ seen) { m := x };
          seen := seen \cup {m};
    r2:   acks := acks \cup {m}
        }
  }
}
*)
\* BEGIN TRANSLATION (chksum(pcal) = "832ab421" /\ chksum(tla) = "e2542c53")
CONSTANT defaultInitValue
VARIABLES pc, msgs, acks, sent, seen, m

vars == << pc, msgs, acks, sent, seen, m >>

ProcSet == (Senders) \cup (Receivers)

Init == (* Global variables *)
        /\ msgs = {}
        /\ acks = {}
        (* Process Sender *)
        /\ sent = [self \in Senders |-> FALSE]
        (* Process Receiver *)
        /\ seen = [self \in Receivers |-> {}]
        /\ m = [self \in Receivers |-> defaultInitValue]
        /\ pc = [self \in ProcSet |-> CASE self \in Senders -> "s1"
                                        [] self \in Receivers -> "r1"]

s1(self) == /\ pc[self] = "s1"
            /\ msgs' = (msgs \cup {self})
            /\ sent' = [sent EXCEPT ![self] = TRUE]
            /\ pc' = [pc EXCEPT ![self] = "s2"]
            /\ UNCHANGED << acks, seen, m >>

s2(self) == /\ pc[self] = "s2"
            /\ self \in acks
            /\ pc' = [pc EXCEPT ![self] = "Done"]
            /\ UNCHANGED << msgs, acks, sent, seen, m >>

Sender(self) == s1(self) \/ s2(self)

r1(self) == /\ pc[self] = "r1"
            /\ IF seen[self] /= Senders
                  THEN /\ \E x \in msgs \ seen[self]:
                            m' = [m EXCEPT ![self] = x]
                       /\ seen' = [seen EXCEPT ![self] = seen[self] \cup {m'[self]}]
                       /\ pc' = [pc EXCEPT ![self] = "r2"]
                  ELSE /\ pc' = [pc EXCEPT ![self] = "Done"]
                       /\ UNCHANGED << seen, m >>
            /\ UNCHANGED << msgs, acks, sent >>

r2(self) == /\ pc[self] = "r2"
            /\ acks' = (acks \cup {m[self]})
            /\ pc' = [pc EXCEPT ![self] = "r1"]
            /\ UNCHANGED << msgs, sent, seen, m >>

Receiver(self) == r1(self) \/ r2(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in Senders: Sender(self))
           \/ (\E self \in Receivers: Receiver(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 

====
