---- MODULE FatalHandledFail ----
CONSTANTS Fatal
VARIABLES posted, handled
vars == <<posted, handled>>
Init == posted = {} /\ handled = {}
Post == \E e \in Fatal : e \notin posted /\ posted' = posted \cup {e} /\ handled' = handled
Handle == \E e \in posted : e \notin handled /\ handled' = handled \cup {e} /\ posted' = posted
Idle == UNCHANGED vars
Next == Post \/ Handle \/ Idle
\* Missing WF_vars(Handle) -> posted fatal event may never be handled
Spec == Init /\ [][Next]_vars
FatalHandled == \A e \in Fatal : [](e \in posted => <>(e \in handled))
====
