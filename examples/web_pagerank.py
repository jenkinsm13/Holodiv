"""PageRank transition matrix with dangling nodes."""

import holodiv as hd


def main() -> None:
    # The middle row represents a page with no outgoing links.
    adjacency = hd.array([
        [0, 1, 1],
        [0, 0, 0],
        [1, 0, 0],
    ])

    out_degree = adjacency.sum(axis=1, keepdims=True)
    out_matrix = hd.ones_like(adjacency) * out_degree
    transition = adjacency / out_matrix

    print("Adjacency matrix:\n", adjacency.array)
    print("Normalized rows before dangling-node handling:\n", transition.array)

    # PageRank assigns a uniform transition to each page from a dangling node.
    dangling = out_degree.array[:, 0] == 0
    transition[dangling] = 1 / adjacency.shape[1]
    print("PageRank transition matrix:\n", transition.array)


if __name__ == "__main__":
    main()
