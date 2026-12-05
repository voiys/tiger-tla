---- MODULE ZenonCases ----
CONSTANT r, i
VARIABLE x
Zenon == TRUE (*{ by (prover:"zenon") }*)
THEOREM DOMAIN [r EXCEPT !.a.b = TRUE, !.b[i] = @] = DOMAIN r BY Zenon
THEOREM (x' = x) => [FALSE]_x BY Zenon
THEOREM <<TRUE>>_x => x' # x BY Zenon
THEOREM ([][FALSE]_x) \/ ~([][FALSE]_x) BY Zenon
THEOREM (<><<TRUE>>_x) \/ ~(<><<TRUE>>_x) BY Zenon
THEOREM ASSUME WF_x(x' # x), SF_x(x' # x), \AA y : y = y, \EE z : z = z PROVE x = x BY Zenon
THEOREM \AA y : y = y BY Zenon
THEOREM \EE y : y = y BY Zenon
THEOREM WF_x(x' # x) BY Zenon
THEOREM SF_x(x' # x) BY Zenon
THEOREM ASSUME WF_x(x' # x) PROVE DOMAIN [r EXCEPT !.a.b = TRUE] = DOMAIN r BY Zenon
THEOREM [FALSE]_x => x' # x BY Zenon
THEOREM [(\AA y : y = y) EXCEPT ![WF_x(x' # x)] = TRUE] = r BY Zenon
====
