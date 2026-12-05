---- MODULE SVGFixture ----
\* Every ASSUME below holds under TLC with CommunityModules (tlc2.overrides.SVG).
EXTENDS SVG, Integers, Sequences, TLC, IOUtils

E(n, a, c, t) == [name |-> n, attrs |-> a, children |-> c, innerText |-> t]

\* SVGElemToString: attributes as record, empty tuple, function
ASSUME SVGElemToString(E("test", [a |-> "10"], <<>>, "")) = "<test a='10'></test>"
ASSUME SVGElemToString(E("test", <<>>, <<>>, "")) = "<test></test>"
ASSUME SVGElemToString(E("test", ("a" :> "10" @@ "b" :> "20"), <<>>, "")) = "<test a='10' b='20'></test>"
\* children as tuple, as function with domain 1..n, as function constructor; innerText before children
ASSUME LET c == E("child", [c |-> "10"], <<>>, "") IN
       /\ SVGElemToString(E("test", [a |-> "10"], <<c>>, "hello")) = "<test a='10'>hello<child c='10'></child></test>"
       /\ SVGElemToString(E("test", [a |-> "10"], (1 :> c), "")) = "<test a='10'><child c='10'></child></test>"
ASSUME SVGElemToString(Group([i \in 1..2 |-> Circle(i, i, i, <<>>)], <<>>))
         = "<g><circle cx='1' cy='1' r='1'></circle><circle cx='2' cy='2' r='2'></circle></g>"
\* '_' in attribute names becomes '-'; "<<" and ">>" in innerText are escaped, nothing else is
ASSUME SVGElemToString(Group(<<>>, ("stroke_dash_array" :> "v_1"))) = "<g stroke-dash-array='v_1'></g>"
ASSUME SVGElemToString(Text(0, 0, ToString(<<1, 2, 3>>) \o " & <b>", <<>>))
         = "<text x='0' y='0'>&lt;&lt;1, 2, 3&gt;&gt; & <b></text>"

\* NodeOfRingNetwork: (int) (c + r * cos/sin((2 * PI / m) * n)), truncated towards zero
ASSUME [n \in 0..3 |-> NodeOfRingNetwork(10, 10, 6, n, 3)]
         = (0 :> [x |-> 16, y |-> 10] @@ 1 :> [x |-> 7, y |-> 15] @@ 2 :> [x |-> 6, y |-> 4] @@ 3 :> [x |-> 16, y |-> 9])
ASSUME /\ NodeOfRingNetwork(0, 0, 10, 1, 3) = [x |-> -4, y |-> 8]
       /\ NodeOfRingNetwork(0, 0, 10, 2, 3) = [x |-> -5, y |-> -8]
       /\ NodeOfRingNetwork(-7, -7, 3, 5, 8) = [x |-> -9, y |-> -9]

\* PointOnLine: the override truncates towards zero where \div rounds down
ASSUME /\ PointOnLine([x |-> 0, y |-> 0], [x |-> -5, y |-> 5], 2) = [x |-> -2, y |-> 2]
       /\ PointOnLine([x |-> -9, y |-> -1], [x |-> 4, y |-> -8], 3) = [x |-> -4, y |-> -3]
       /\ PointOnLine([x |-> 1, y |-> 2], [x |-> 6, y |-> 6], 4) = [x |-> 2, y |-> 3]

\* SVGSerialize writes <prefix><3-digit frame>.svg
ASSUME LET doc == SVGDoc(Circle(25, 25, 15, <<>>), 0, 0, 50, 50, <<>>) IN
       /\ SVGSerialize(doc, "build/io/svg_frame_", 7).exitValue = 0
       /\ Deserialize("build/io/svg_frame_007.svg", [format |-> "TXT", charset |-> "UTF-8"]).stdout
            = "<svg xmlns:xlink='http://www.w3.org/1999/xlink' xmlns='http://www.w3.org/2000/svg' viewBox='0 0 50 50'><circle cx='25' cy='25' r='15'></circle></svg>"
====
