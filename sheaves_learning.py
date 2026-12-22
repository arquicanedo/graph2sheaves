from collections import Counter

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage


# One row of unit length per name, from name -> Counter of items, weighted by positive pointwise
# mutual information. Items seen with a single name cannot make two names similar.
def _vectors(rows):
    spread = Counter(item for row in rows for item in row)
    column = {item: i for i, item in enumerate(item for item, n in spread.items() if n > 1)}
    cells = [(r, column[item], n) for r, row in enumerate(rows) for item, n in row.items() if item in column]
    if not cells:
        return sparse.csr_matrix((len(rows), 1))
    r, c, n = (np.array(x) for x in zip(*cells))
    values = n.astype(float)
    # How common a name is counts all its items, also the ones left out
    by_row, by_item = np.array([sum(row.values()) for row in rows]), np.bincount(c, values)
    values = np.maximum(np.log(values * by_row.sum() / (by_row[r] * by_item[c])), 0)
    M = sparse.csr_matrix((values, (r, c)), shape=(len(rows), len(column)))
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    return sparse.diags(np.divide(1, norms, out=np.zeros_like(norms), where=norms > 0)) @ M


def shape_similarity(shapes):
    """How alike the stalks are, from 0 to 1, as a matrix in the order of `shapes`.

    `shapes` is point -> Counter of seed shapes, as given by Sheaf.point_shapes(). Half of the
    similarity comes from whole shapes and half from their single connectors.
    """
    singles = []
    for shape_counts in shapes.values():
        row = Counter()
        for shape, n in shape_counts.items():
            for connector in shape:
                row[connector] += n
        singles.append(row)
    grids = [(M @ M.T).toarray() for M in (_vectors(list(shapes.values())), _vectors(singles))]
    return (grids[0] + grids[1]) / 2


def group_shapes(shapes, min_count=30, similarity=.1):
    """Groups of points whose stalks are alike, from the most alike to the least.

    Points with fewer than `min_count` seeds, and points that are not alike enough to any group,
    are left out. `similarity` is the average that two groups need to be joined. The defaults
    were chosen on English text: see experiments/word_classes. Memory grows with the square of
    the number of points that have enough seeds.
    """
    shapes = {point: counts for point, counts in shapes.items() if sum(counts.values()) >= min_count}
    if len(shapes) < 2:
        return []
    points, S = list(shapes), shape_similarity(shapes)
    distances = np.clip(1 - S[np.triu_indices(len(points), 1)], 0, None)
    labels = fcluster(linkage(distances, 'average'), 1 - similarity, 'distance')
    groups = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        if len(members) > 1:
            inner = S[np.ix_(members, members)]
            closeness = (inner.sum(axis=1) - inner.diagonal()) / (len(members) - 1)
            order = np.argsort(-closeness, kind='stable')
            groups.append((closeness.mean(), [points[members[i]] for i in order]))
    groups.sort(key=lambda g: -g[0])
    return [members for _, members in groups]


def split_vectors(vectors, pieces=2):
    """The piece, from 0, that each row belongs to. Rows that point the same way go together.

    Uses Ward clustering, which did best on nouns with two known senses: see
    experiments/word_senses. It always gives `pieces` pieces, whether or not the rows are really
    of several kinds.
    """
    vectors = np.asarray(vectors, dtype=float)
    if not 1 <= pieces <= len(vectors):
        raise ValueError('cannot make %d pieces of %d seeds' % (pieces, len(vectors)))
    if pieces == 1:
        return np.zeros(len(vectors), dtype=int)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.where(norms > 0, norms, 1)
    return fcluster(linkage(unit, 'ward'), pieces, 'maxclust') - 1
