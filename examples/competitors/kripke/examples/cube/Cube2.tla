------------------------------- MODULE Cube2 -------------------------------
(* A 2 x 2 x 2 cube as a state machine. A state is the six faces, each a  *)
(* tuple of 4 stickers read row by row as seen from outside (Up with      *)
(* Front below it, Down with Front above it, the others upright). A step  *)
(* turns one face's layer. Asked to show that the cube is never solved, a *)
(* model checker answers with a shortest sequence of turns that solves    *)
(* it. Printed by `kripke-puzzle cube --print-spec 2` from the cube's     *)
(* geometry; docs/tutorials/cube.md explains it.                          *)

CONSTANT Start  \* the position to solve: a record of the six faces

VARIABLES up, down, front, back, left, right

Init ==
    /\ up = Start.up
    /\ down = Start.down
    /\ front = Start.front
    /\ back = Start.back
    /\ left = Start.left
    /\ right = Start.right

\* Only Up, Right and Front turn. Without centers nothing says which way
\* up the cube is, and turning Down is turning Up and the whole cube, so
\* these three reach every position; the corner they never move (down,
\* back, left) holds the cube still.

UpClockwise ==
    /\ up' = <<up[3], up[1], up[4], up[2]>>
    /\ front' = <<right[1], right[2], front[3], front[4]>>
    /\ back' = <<left[1], left[2], back[3], back[4]>>
    /\ left' = <<front[1], front[2], left[3], left[4]>>
    /\ right' = <<back[1], back[2], right[3], right[4]>>
    /\ UNCHANGED down

UpHalf ==
    /\ up' = <<up[4], up[3], up[2], up[1]>>
    /\ front' = <<back[1], back[2], front[3], front[4]>>
    /\ back' = <<front[1], front[2], back[3], back[4]>>
    /\ left' = <<right[1], right[2], left[3], left[4]>>
    /\ right' = <<left[1], left[2], right[3], right[4]>>
    /\ UNCHANGED down

UpCounter ==
    /\ up' = <<up[2], up[4], up[1], up[3]>>
    /\ front' = <<left[1], left[2], front[3], front[4]>>
    /\ back' = <<right[1], right[2], back[3], back[4]>>
    /\ left' = <<back[1], back[2], left[3], left[4]>>
    /\ right' = <<front[1], front[2], right[3], right[4]>>
    /\ UNCHANGED down

RightClockwise ==
    /\ up' = <<up[1], front[2], up[3], front[4]>>
    /\ down' = <<down[1], back[3], down[3], back[1]>>
    /\ front' = <<front[1], down[2], front[3], down[4]>>
    /\ back' = <<up[4], back[2], up[2], back[4]>>
    /\ right' = <<right[3], right[1], right[4], right[2]>>
    /\ UNCHANGED left

RightHalf ==
    /\ up' = <<up[1], down[2], up[3], down[4]>>
    /\ down' = <<down[1], up[2], down[3], up[4]>>
    /\ front' = <<front[1], back[3], front[3], back[1]>>
    /\ back' = <<front[4], back[2], front[2], back[4]>>
    /\ right' = <<right[4], right[3], right[2], right[1]>>
    /\ UNCHANGED left

RightCounter ==
    /\ up' = <<up[1], back[3], up[3], back[1]>>
    /\ down' = <<down[1], front[2], down[3], front[4]>>
    /\ front' = <<front[1], up[2], front[3], up[4]>>
    /\ back' = <<down[4], back[2], down[2], back[4]>>
    /\ right' = <<right[2], right[4], right[1], right[3]>>
    /\ UNCHANGED left

FrontClockwise ==
    /\ up' = <<up[1], up[2], left[4], left[2]>>
    /\ down' = <<right[3], right[1], down[3], down[4]>>
    /\ front' = <<front[3], front[1], front[4], front[2]>>
    /\ left' = <<left[1], down[1], left[3], down[2]>>
    /\ right' = <<up[3], right[2], up[4], right[4]>>
    /\ UNCHANGED back

FrontHalf ==
    /\ up' = <<up[1], up[2], down[2], down[1]>>
    /\ down' = <<up[4], up[3], down[3], down[4]>>
    /\ front' = <<front[4], front[3], front[2], front[1]>>
    /\ left' = <<left[1], right[3], left[3], right[1]>>
    /\ right' = <<left[4], right[2], left[2], right[4]>>
    /\ UNCHANGED back

FrontCounter ==
    /\ up' = <<up[1], up[2], right[1], right[3]>>
    /\ down' = <<left[2], left[4], down[3], down[4]>>
    /\ front' = <<front[2], front[4], front[1], front[3]>>
    /\ left' = <<left[1], up[4], left[3], up[3]>>
    /\ right' = <<down[2], right[2], down[1], right[4]>>
    /\ UNCHANGED back

\* Any turn is one step: a solution's length counts half turns as one.
Next ==
    \/ UpClockwise
    \/ UpHalf
    \/ UpCounter
    \/ RightClockwise
    \/ RightHalf
    \/ RightCounter
    \/ FrontClockwise
    \/ FrontHalf
    \/ FrontCounter

\* Quarter turns only: a half turn is two steps.
NextQuarter ==
    \/ UpClockwise
    \/ UpCounter
    \/ RightClockwise
    \/ RightCounter
    \/ FrontClockwise
    \/ FrontCounter

Uniform(face) == \A i \in DOMAIN face : face[i] = face[1]

Solved ==
    /\ Uniform(up)
    /\ Uniform(down)
    /\ Uniform(front)
    /\ Uniform(back)
    /\ Uniform(left)
    /\ Uniform(right)

\* "The cube is never solved." Its violation is a behavior that solves it,
\* and breadth-first search gives a shortest one.
Unsolved == ~Solved
============================================================================
