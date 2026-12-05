------------------------------- MODULE Sudoku -------------------------------
(* A Sudoku as a state machine: a state is a grid, a step writes one digit  *)
(* into an empty cell where the rules allow it. A model checker asked to    *)
(* show that the grid is never full answers with a behavior that fills it:  *)
(* the counterexample is the solution. docs/tutorials/sudoku.md builds this *)
(* module step by step.                                                     *)
EXTENDS Naturals, FiniteSets

CONSTANTS
    Given,  \* the puzzle: a tuple of 9 rows of 9 numbers, 0 an empty cell
    Found   \* a solution found before, for NoOther; any grid otherwise

VARIABLE grid

Digits == 1..9
Cells == Digits \X Digits

\* The top left cell of the box a row or column belongs to: 1, 4 or 7.
Corner(i) == 3 * ((i - 1) \div 3) + 1

\* Whether digit v may go into row r, column c: it is in neither that row,
\* that column nor that box yet.
Fits(r, c, v) ==
    /\ \A j \in Digits : grid[r][j] # v
    /\ \A i \in Digits : grid[i][c] # v
    /\ \A i \in Corner(r)..(Corner(r) + 2), j \in Corner(c)..(Corner(c) + 2) :
           grid[i][j] # v

Empty == {p \in Cells : grid[p[1]][p[2]] = 0}

\* The first empty cell, by rows.
First ==
    CHOOSE p \in Empty :
        \A q \in Empty : p[1] < q[1] \/ (p[1] = q[1] /\ p[2] <= q[2])

Fill(r, c) ==
    \E v \in Digits :
        /\ Fits(r, c, v)
        /\ grid' = [grid EXCEPT ![r][c] = v]

Init == grid = Given

\* A step fills the first empty cell. Any order of filling reaches the same
\* full grids, so one order is enough: the states are the partial fillings
\* in that order, a tree.
Next == Empty # {} /\ Fill(First[1], First[2])

\* A step fills any empty cell: the same solutions, and every order of
\* writing the same digits a different path to them. The tutorial runs
\* this one to show what the choice of Next costs.
NextAny == \E p \in Empty : Fill(p[1], p[2])

\* The digits that fit a cell now.
Candidates(p) == {v \in Digits : Fits(p[1], p[2], v)}

\* How many digits fit each empty cell.
Counts == [p \in Empty |-> Cardinality(Candidates(p))]

\* A place where the function n is least. The function is an argument,
\* so it is computed once and then looked up; written as a LET inside the
\* CHOOSE it would be computed again for every p tried (the tutorial
\* measures both).
Least(n) == CHOOSE p \in DOMAIN n : \A q \in DOMAIN n : n[p] <= n[q]

\* An empty cell with the fewest candidates: the cell a person looks for.
\* A cell with one candidate is filled without a choice, and a cell with
\* none ends the branch at once, so the tree of fillings stays narrow.
Tightest == Least(Counts)

\* A step fills a cell with the fewest candidates. The cell is bound once
\* by the quantifier, not chosen again at each use.
NextTightest == Empty # {} /\ \E p \in {Tightest} : Fill(p[1], p[2])

TypeOK == grid \in [Digits -> [Digits -> 0..9]]

\* "The grid is never full." Checked as an invariant, its violation is a
\* behavior ending in a full grid, every digit placed by the rules.
Unsolved == Empty # {}

\* "The only full grid is Found." Its violation is a second solution.
NoOther == Empty # {} \/ grid = Found
=============================================================================
