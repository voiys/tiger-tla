------------------------------- MODULE Cube3 -------------------------------
(* A 3 x 3 x 3 cube as a state machine. A state is the six faces, each a  *)
(* tuple of 9 stickers read row by row as seen from outside (Up with      *)
(* Front below it, Down with Front above it, the others upright). A step  *)
(* turns one face's layer. Asked to show that the cube is never solved, a *)
(* model checker answers with a shortest sequence of turns that solves    *)
(* it. Printed by `kripke-puzzle cube --print-spec 3` from the cube's     *)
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

UpClockwise ==
    /\ up' = <<up[7], up[4], up[1], up[8], up[5], up[2], up[9], up[6], up[3]>>
    /\ front' = <<right[1], right[2], right[3], front[4], front[5], front[6], front[7], front[8], front[9]>>
    /\ back' = <<left[1], left[2], left[3], back[4], back[5], back[6], back[7], back[8], back[9]>>
    /\ left' = <<front[1], front[2], front[3], left[4], left[5], left[6], left[7], left[8], left[9]>>
    /\ right' = <<back[1], back[2], back[3], right[4], right[5], right[6], right[7], right[8], right[9]>>
    /\ UNCHANGED down

UpHalf ==
    /\ up' = <<up[9], up[8], up[7], up[6], up[5], up[4], up[3], up[2], up[1]>>
    /\ front' = <<back[1], back[2], back[3], front[4], front[5], front[6], front[7], front[8], front[9]>>
    /\ back' = <<front[1], front[2], front[3], back[4], back[5], back[6], back[7], back[8], back[9]>>
    /\ left' = <<right[1], right[2], right[3], left[4], left[5], left[6], left[7], left[8], left[9]>>
    /\ right' = <<left[1], left[2], left[3], right[4], right[5], right[6], right[7], right[8], right[9]>>
    /\ UNCHANGED down

UpCounter ==
    /\ up' = <<up[3], up[6], up[9], up[2], up[5], up[8], up[1], up[4], up[7]>>
    /\ front' = <<left[1], left[2], left[3], front[4], front[5], front[6], front[7], front[8], front[9]>>
    /\ back' = <<right[1], right[2], right[3], back[4], back[5], back[6], back[7], back[8], back[9]>>
    /\ left' = <<back[1], back[2], back[3], left[4], left[5], left[6], left[7], left[8], left[9]>>
    /\ right' = <<front[1], front[2], front[3], right[4], right[5], right[6], right[7], right[8], right[9]>>
    /\ UNCHANGED down

DownClockwise ==
    /\ down' = <<down[7], down[4], down[1], down[8], down[5], down[2], down[9], down[6], down[3]>>
    /\ front' = <<front[1], front[2], front[3], front[4], front[5], front[6], left[7], left[8], left[9]>>
    /\ back' = <<back[1], back[2], back[3], back[4], back[5], back[6], right[7], right[8], right[9]>>
    /\ left' = <<left[1], left[2], left[3], left[4], left[5], left[6], back[7], back[8], back[9]>>
    /\ right' = <<right[1], right[2], right[3], right[4], right[5], right[6], front[7], front[8], front[9]>>
    /\ UNCHANGED up

DownHalf ==
    /\ down' = <<down[9], down[8], down[7], down[6], down[5], down[4], down[3], down[2], down[1]>>
    /\ front' = <<front[1], front[2], front[3], front[4], front[5], front[6], back[7], back[8], back[9]>>
    /\ back' = <<back[1], back[2], back[3], back[4], back[5], back[6], front[7], front[8], front[9]>>
    /\ left' = <<left[1], left[2], left[3], left[4], left[5], left[6], right[7], right[8], right[9]>>
    /\ right' = <<right[1], right[2], right[3], right[4], right[5], right[6], left[7], left[8], left[9]>>
    /\ UNCHANGED up

DownCounter ==
    /\ down' = <<down[3], down[6], down[9], down[2], down[5], down[8], down[1], down[4], down[7]>>
    /\ front' = <<front[1], front[2], front[3], front[4], front[5], front[6], right[7], right[8], right[9]>>
    /\ back' = <<back[1], back[2], back[3], back[4], back[5], back[6], left[7], left[8], left[9]>>
    /\ left' = <<left[1], left[2], left[3], left[4], left[5], left[6], front[7], front[8], front[9]>>
    /\ right' = <<right[1], right[2], right[3], right[4], right[5], right[6], back[7], back[8], back[9]>>
    /\ UNCHANGED up

FrontClockwise ==
    /\ up' = <<up[1], up[2], up[3], up[4], up[5], up[6], left[9], left[6], left[3]>>
    /\ down' = <<right[7], right[4], right[1], down[4], down[5], down[6], down[7], down[8], down[9]>>
    /\ front' = <<front[7], front[4], front[1], front[8], front[5], front[2], front[9], front[6], front[3]>>
    /\ left' = <<left[1], left[2], down[1], left[4], left[5], down[2], left[7], left[8], down[3]>>
    /\ right' = <<up[7], right[2], right[3], up[8], right[5], right[6], up[9], right[8], right[9]>>
    /\ UNCHANGED back

FrontHalf ==
    /\ up' = <<up[1], up[2], up[3], up[4], up[5], up[6], down[3], down[2], down[1]>>
    /\ down' = <<up[9], up[8], up[7], down[4], down[5], down[6], down[7], down[8], down[9]>>
    /\ front' = <<front[9], front[8], front[7], front[6], front[5], front[4], front[3], front[2], front[1]>>
    /\ left' = <<left[1], left[2], right[7], left[4], left[5], right[4], left[7], left[8], right[1]>>
    /\ right' = <<left[9], right[2], right[3], left[6], right[5], right[6], left[3], right[8], right[9]>>
    /\ UNCHANGED back

FrontCounter ==
    /\ up' = <<up[1], up[2], up[3], up[4], up[5], up[6], right[1], right[4], right[7]>>
    /\ down' = <<left[3], left[6], left[9], down[4], down[5], down[6], down[7], down[8], down[9]>>
    /\ front' = <<front[3], front[6], front[9], front[2], front[5], front[8], front[1], front[4], front[7]>>
    /\ left' = <<left[1], left[2], up[9], left[4], left[5], up[8], left[7], left[8], up[7]>>
    /\ right' = <<down[3], right[2], right[3], down[2], right[5], right[6], down[1], right[8], right[9]>>
    /\ UNCHANGED back

BackClockwise ==
    /\ up' = <<right[3], right[6], right[9], up[4], up[5], up[6], up[7], up[8], up[9]>>
    /\ down' = <<down[1], down[2], down[3], down[4], down[5], down[6], left[1], left[4], left[7]>>
    /\ back' = <<back[7], back[4], back[1], back[8], back[5], back[2], back[9], back[6], back[3]>>
    /\ left' = <<up[3], left[2], left[3], up[2], left[5], left[6], up[1], left[8], left[9]>>
    /\ right' = <<right[1], right[2], down[9], right[4], right[5], down[8], right[7], right[8], down[7]>>
    /\ UNCHANGED front

BackHalf ==
    /\ up' = <<down[9], down[8], down[7], up[4], up[5], up[6], up[7], up[8], up[9]>>
    /\ down' = <<down[1], down[2], down[3], down[4], down[5], down[6], up[3], up[2], up[1]>>
    /\ back' = <<back[9], back[8], back[7], back[6], back[5], back[4], back[3], back[2], back[1]>>
    /\ left' = <<right[9], left[2], left[3], right[6], left[5], left[6], right[3], left[8], left[9]>>
    /\ right' = <<right[1], right[2], left[7], right[4], right[5], left[4], right[7], right[8], left[1]>>
    /\ UNCHANGED front

BackCounter ==
    /\ up' = <<left[7], left[4], left[1], up[4], up[5], up[6], up[7], up[8], up[9]>>
    /\ down' = <<down[1], down[2], down[3], down[4], down[5], down[6], right[9], right[6], right[3]>>
    /\ back' = <<back[3], back[6], back[9], back[2], back[5], back[8], back[1], back[4], back[7]>>
    /\ left' = <<down[7], left[2], left[3], down[8], left[5], left[6], down[9], left[8], left[9]>>
    /\ right' = <<right[1], right[2], up[1], right[4], right[5], up[2], right[7], right[8], up[3]>>
    /\ UNCHANGED front

LeftClockwise ==
    /\ up' = <<back[9], up[2], up[3], back[6], up[5], up[6], back[3], up[8], up[9]>>
    /\ down' = <<front[1], down[2], down[3], front[4], down[5], down[6], front[7], down[8], down[9]>>
    /\ front' = <<up[1], front[2], front[3], up[4], front[5], front[6], up[7], front[8], front[9]>>
    /\ back' = <<back[1], back[2], down[7], back[4], back[5], down[4], back[7], back[8], down[1]>>
    /\ left' = <<left[7], left[4], left[1], left[8], left[5], left[2], left[9], left[6], left[3]>>
    /\ UNCHANGED right

LeftHalf ==
    /\ up' = <<down[1], up[2], up[3], down[4], up[5], up[6], down[7], up[8], up[9]>>
    /\ down' = <<up[1], down[2], down[3], up[4], down[5], down[6], up[7], down[8], down[9]>>
    /\ front' = <<back[9], front[2], front[3], back[6], front[5], front[6], back[3], front[8], front[9]>>
    /\ back' = <<back[1], back[2], front[7], back[4], back[5], front[4], back[7], back[8], front[1]>>
    /\ left' = <<left[9], left[8], left[7], left[6], left[5], left[4], left[3], left[2], left[1]>>
    /\ UNCHANGED right

LeftCounter ==
    /\ up' = <<front[1], up[2], up[3], front[4], up[5], up[6], front[7], up[8], up[9]>>
    /\ down' = <<back[9], down[2], down[3], back[6], down[5], down[6], back[3], down[8], down[9]>>
    /\ front' = <<down[1], front[2], front[3], down[4], front[5], front[6], down[7], front[8], front[9]>>
    /\ back' = <<back[1], back[2], up[7], back[4], back[5], up[4], back[7], back[8], up[1]>>
    /\ left' = <<left[3], left[6], left[9], left[2], left[5], left[8], left[1], left[4], left[7]>>
    /\ UNCHANGED right

RightClockwise ==
    /\ up' = <<up[1], up[2], front[3], up[4], up[5], front[6], up[7], up[8], front[9]>>
    /\ down' = <<down[1], down[2], back[7], down[4], down[5], back[4], down[7], down[8], back[1]>>
    /\ front' = <<front[1], front[2], down[3], front[4], front[5], down[6], front[7], front[8], down[9]>>
    /\ back' = <<up[9], back[2], back[3], up[6], back[5], back[6], up[3], back[8], back[9]>>
    /\ right' = <<right[7], right[4], right[1], right[8], right[5], right[2], right[9], right[6], right[3]>>
    /\ UNCHANGED left

RightHalf ==
    /\ up' = <<up[1], up[2], down[3], up[4], up[5], down[6], up[7], up[8], down[9]>>
    /\ down' = <<down[1], down[2], up[3], down[4], down[5], up[6], down[7], down[8], up[9]>>
    /\ front' = <<front[1], front[2], back[7], front[4], front[5], back[4], front[7], front[8], back[1]>>
    /\ back' = <<front[9], back[2], back[3], front[6], back[5], back[6], front[3], back[8], back[9]>>
    /\ right' = <<right[9], right[8], right[7], right[6], right[5], right[4], right[3], right[2], right[1]>>
    /\ UNCHANGED left

RightCounter ==
    /\ up' = <<up[1], up[2], back[7], up[4], up[5], back[4], up[7], up[8], back[1]>>
    /\ down' = <<down[1], down[2], front[3], down[4], down[5], front[6], down[7], down[8], front[9]>>
    /\ front' = <<front[1], front[2], up[3], front[4], front[5], up[6], front[7], front[8], up[9]>>
    /\ back' = <<down[9], back[2], back[3], down[6], back[5], back[6], down[3], back[8], back[9]>>
    /\ right' = <<right[3], right[6], right[9], right[2], right[5], right[8], right[1], right[4], right[7]>>
    /\ UNCHANGED left

\* Any turn is one step: a solution's length counts half turns as one.
Next ==
    \/ UpClockwise
    \/ UpHalf
    \/ UpCounter
    \/ DownClockwise
    \/ DownHalf
    \/ DownCounter
    \/ FrontClockwise
    \/ FrontHalf
    \/ FrontCounter
    \/ BackClockwise
    \/ BackHalf
    \/ BackCounter
    \/ LeftClockwise
    \/ LeftHalf
    \/ LeftCounter
    \/ RightClockwise
    \/ RightHalf
    \/ RightCounter

\* Quarter turns only: a half turn is two steps.
NextQuarter ==
    \/ UpClockwise
    \/ UpCounter
    \/ DownClockwise
    \/ DownCounter
    \/ FrontClockwise
    \/ FrontCounter
    \/ BackClockwise
    \/ BackCounter
    \/ LeftClockwise
    \/ LeftCounter
    \/ RightClockwise
    \/ RightCounter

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
