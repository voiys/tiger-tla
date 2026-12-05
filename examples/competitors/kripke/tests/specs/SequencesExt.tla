---------------------------- MODULE SequencesExt ----------------------------
\* A stand-in for the CommunityModules' SequencesExt, for tests: kripke
\* gives these natively, as TLC's Java overrides do, by module, name and
\* arity; the bodies are never evaluated.
SetToSeq(S) == CHOOSE v \in {} : TRUE
SetToSeqs(S) == CHOOSE v \in {} : TRUE
Contains(s, e) == CHOOSE v \in {} : TRUE
LongestCommonPrefix(S) == CHOOSE v \in {} : TRUE
FoldSeq(op(_, _), base, seq) == CHOOSE v \in {} : TRUE
FoldLeft(op(_, _), base, seq) == CHOOSE v \in {} : TRUE
FoldRight(op(_, _), seq, base) == CHOOSE v \in {} : TRUE
FoldLeftDomain(op(_, _), base, seq) == CHOOSE v \in {} : TRUE
FoldRightDomain(op(_, _), seq, base) == CHOOSE v \in {} : TRUE
IsPrefix(s, t) == CHOOSE v \in {} : TRUE
SelectInSeq(seq, Test(_)) == CHOOSE v \in {} : TRUE
SelectInSubSeq(seq, from, to, Test(_)) == CHOOSE v \in {} : TRUE
SelectLastInSeq(seq, Test(_)) == CHOOSE v \in {} : TRUE
SelectLastInSubSeq(seq, from, to, Test(_)) == CHOOSE v \in {} : TRUE
RemoveFirst(s, e) == CHOOSE v \in {} : TRUE
RemoveFirstMatch(s, Test(_)) == CHOOSE v \in {} : TRUE
Suffixes(s) == CHOOSE v \in {} : TRUE
AllSubSeqs(s) == CHOOSE v \in {} : TRUE
ReplaceFirstSubSeq(r, s, t) == CHOOSE v \in {} : TRUE
ReplaceAllSubSeqs(r, s, t) == CHOOSE v \in {} : TRUE
=============================================================================
