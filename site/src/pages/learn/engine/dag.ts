/**
 * Concept-dependency DAG layout for the /learn syllabus (pure, DOM-free).
 * Edges are the transitive reduction of `prerequisites`, so the picture shows
 * the direct dependencies of motion blueprint §3 (1→2→3→4→{5,6}→7→8).
 */
export interface DagChapter {
  readonly slug: string;
  readonly index: number;
  readonly prerequisites: ReadonlyArray<string>;
}

export interface DagNode {
  readonly slug: string;
  readonly column: number;
  readonly row: number;
}

export interface DagLayout {
  readonly nodes: ReadonlyArray<DagNode>;
  readonly edges: ReadonlyArray<{ readonly from: string; readonly to: string }>;
  readonly columns: number;
  readonly rows: number;
}

export const layoutDag = (chapters: ReadonlyArray<DagChapter>): DagLayout => {
  const bySlug = new Map(chapters.map((chapter) => [chapter.slug, chapter]));
  const ancestors = new Map<string, ReadonlySet<string>>();
  const ancestorsOf = (slug: string, seen: ReadonlySet<string> = new Set()): ReadonlySet<string> => {
    const cached = ancestors.get(slug);
    if (cached !== undefined) return cached;
    const out = new Set<string>();
    for (const parent of bySlug.get(slug)?.prerequisites ?? []) {
      if (seen.has(parent) || !bySlug.has(parent)) continue;
      out.add(parent);
      for (const grand of ancestorsOf(parent, new Set([...seen, slug]))) out.add(grand);
    }
    ancestors.set(slug, out);
    return out;
  };

  const edges: Array<{ from: string; to: string }> = [];
  for (const chapter of chapters) {
    const direct = chapter.prerequisites.filter((parent) => bySlug.has(parent));
    for (const parent of direct) {
      const implied = direct.some((other) => other !== parent && ancestorsOf(other).has(parent));
      if (!implied) edges.push({ from: parent, to: chapter.slug });
    }
  }

  const depth = new Map<string, number>();
  const depthOf = (slug: string, guard = 0): number => {
    const known = depth.get(slug);
    if (known !== undefined) return known;
    const parents = edges.filter((edge) => edge.to === slug).map((edge) => edge.from);
    const value = parents.length === 0 || guard > chapters.length ? 0 : 1 + Math.max(...parents.map((parent) => depthOf(parent, guard + 1)));
    depth.set(slug, value);
    return value;
  };

  const rowsUsed = new Map<number, number>();
  const nodes = [...chapters]
    .sort((a, b) => a.index - b.index)
    .map((chapter) => {
      const column = depthOf(chapter.slug);
      const row = rowsUsed.get(column) ?? 0;
      rowsUsed.set(column, row + 1);
      return { slug: chapter.slug, column, row };
    });
  const columns = nodes.reduce((max, node) => Math.max(max, node.column + 1), 0);
  const rows = nodes.reduce((max, node) => Math.max(max, node.row + 1), 0);
  return { nodes, edges, columns, rows };
};

/** True when no chapter lists a prerequisite with a higher (or equal) index: zero forward references. */
export const hasForwardReference = (chapters: ReadonlyArray<DagChapter>): boolean => {
  const indexOf = new Map(chapters.map((chapter) => [chapter.slug, chapter.index]));
  return chapters.some((chapter) =>
    chapter.prerequisites.some((parent) => (indexOf.get(parent) ?? Number.POSITIVE_INFINITY) >= chapter.index),
  );
};
