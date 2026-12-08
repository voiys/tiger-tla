------------------------- MODULE BillingProjection -------------------------
EXTENDS Integers, Sequences, FiniteSets

(*
  Event-sourced billing subscription projection with out-of-order event queue,
  idempotency deduplication set, and monotonic billing period state transitions.

  Intentionally exercises sequences of records and sets of event IDs beyond
  single-word finite-domain bitpacking, testing the general hash-consed Rust
  engine (`idmode` + `changed_mask` invariant slicing) against Java TLC.
*)

CONSTANTS
  Accounts,
  MaxSeq,
  AllowDupApply

VARIABLES
  pending,      \* Sequence of undelivered billing events (records)
  appliedIds,   \* Set of already-applied event IDs for idempotency
  subStatus,    \* [Accounts -> {"trial", "active", "past_due", "canceled"}]
  balanceCents, \* [Accounts -> Int]
  appliedCount, \* Total non-duplicate events applied
  nextEventId   \* Monotonic event generator counter (1..MaxSeq+1)

vars == <<pending, appliedIds, subStatus, balanceCents, appliedCount, nextEventId>>

EventTypes == {"activate", "charge", "fail_payment", "cancel"}

TypeOK ==
  /\ nextEventId \in 1..(MaxSeq + 1)
  /\ appliedIds \subseteq 1..MaxSeq
  /\ appliedCount \in 0..(MaxSeq + 2)
  /\ subStatus \in [Accounts -> {"trial", "active", "past_due", "canceled"}]
  /\ balanceCents \in [Accounts -> 0..300]
  /\ \A i \in 1..Len(pending) :
       /\ pending[i].id \in 1..MaxSeq
       /\ pending[i].acct \in Accounts
       /\ pending[i].kind \in EventTypes

Init ==
  /\ pending = <<>>
  /\ appliedIds = {}
  /\ subStatus = [a \in Accounts |-> "trial"]
  /\ balanceCents = [a \in Accounts |-> 0]
  /\ appliedCount = 0
  /\ nextEventId = 1

\* Enqueue a new billing event (bounded queue depth 3 for CI tractability).
EmitEvent(a, k) ==
  /\ nextEventId <= MaxSeq
  /\ Len(pending) < 3
  /\ pending' = Append(pending, [id |-> nextEventId, acct |-> a, kind |-> k])
  /\ nextEventId' = nextEventId + 1
  /\ UNCHANGED <<appliedIds, subStatus, balanceCents, appliedCount>>

\* Network redelivery duplicates the head event to test idempotency.
DuplicateHead ==
  /\ Len(pending) > 0
  /\ Len(pending) < 3
  /\ pending' = Append(pending, Head(pending))
  /\ UNCHANGED <<appliedIds, subStatus, balanceCents, appliedCount, nextEventId>>

\* Consume an event from any position (out-of-order delivery) and project state.
ConsumeAt(idx) ==
  /\ idx \in 1..Len(pending)
  /\ LET ev == pending[idx]
         rest == SubSeq(pending, 1, idx - 1) \o SubSeq(pending, idx + 1, Len(pending))
         isDup == ev.id \in appliedIds
     IN /\ pending' = rest
        /\ IF isDup /\ ~AllowDupApply
           THEN UNCHANGED <<appliedIds, subStatus, balanceCents, appliedCount, nextEventId>>
           ELSE /\ appliedIds' = appliedIds \cup {ev.id}
                /\ appliedCount' = appliedCount + 1
                /\ IF ev.kind = "activate" /\ subStatus[ev.acct] \in {"trial", "past_due"}
                   THEN /\ subStatus' = [subStatus EXCEPT ![ev.acct] = "active"]
                        /\ UNCHANGED balanceCents
                   ELSE IF ev.kind = "charge" /\ subStatus[ev.acct] = "active"
                   THEN /\ balanceCents' = [balanceCents EXCEPT ![ev.acct] = @ + 50]
                        /\ UNCHANGED subStatus
                   ELSE IF ev.kind = "fail_payment" /\ subStatus[ev.acct] = "active"
                   THEN /\ subStatus' = [subStatus EXCEPT ![ev.acct] = "past_due"]
                        /\ UNCHANGED balanceCents
                   ELSE IF ev.kind = "cancel" /\ subStatus[ev.acct] # "canceled"
                   THEN /\ subStatus' = [subStatus EXCEPT ![ev.acct] = "canceled"]
                        /\ UNCHANGED balanceCents
                   ELSE UNCHANGED <<subStatus, balanceCents>>
                /\ UNCHANGED nextEventId

Idle ==
  /\ nextEventId > MaxSeq
  /\ pending = <<>>
  /\ UNCHANGED vars

Next ==
  \/ DuplicateHead
  \/ Idle
  \/ \E a \in Accounts, k \in EventTypes : EmitEvent(a, k)
  \/ \E idx \in 1..Len(pending) : ConsumeAt(idx)

Spec == Init /\ [][Next]_vars

\* --- Safety Invariants ---

\* Every unique event ID is applied at most once (idempotency projection guarantee).
IdempotentApply ==
  appliedCount = Cardinality(appliedIds)

\* Trial accounts can never have been charged a non-zero balance.
NoChargeBeforeActive ==
  \A a \in Accounts : subStatus[a] = "trial" => balanceCents[a] = 0

\* Total balance across all accounts is bounded by 50 * appliedCount.
BalanceBounded ==
  \A a \in Accounts : balanceCents[a] <= appliedCount * 50

=============================================================================
