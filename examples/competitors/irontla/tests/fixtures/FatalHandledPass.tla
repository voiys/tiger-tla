---- MODULE FatalHandledPass ----
CONSTANTS Fatal
VARIABLES posted, handled
vars == <<posted, handled>>
Init == posted = {} /\ handled = {}
Post == \E e \in Fatal : e \notin posted /\ posted' = posted \cup {e} /\ handled' = handled
Handle(e) == e \in posted /\ e \notin handled /\ handled' = handled \cup {e} /\ posted' = posted
Idle == UNCHANGED vars
Next == Post \/ (\E e \in Fatal : Handle(e)) \/ Idle
Spec == Init /\ [][Next]_vars /\ (\A e \in Fatal : WF_vars(Handle(e)))
FatalHandled == \A e \in Fatal : [](e \in posted => <>(e \in handled))
====
