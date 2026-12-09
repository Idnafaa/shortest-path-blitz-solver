"""Shortest Path Blitz solver.

Reads the single ``/input/<id>.in`` case and writes ``/output/<id>.out``:
one exact minimum directed-path weight per query, or -1 when unreachable.

Strategy: queries are grouped by source, so each distinct source costs one
search that stops as soon as every target asked from it is settled.  The
search engine is picked from the weight regime of the whole graph:

* all weights equal  -> breadth-first levels (plain reachability for 0);
* max weight <= 64   -> Dial's circular buckets (tentative distances in a
  Dijkstra frontier never spread wider than the largest edge weight);
* otherwise          -> binary-heap Dijkstra with heap entries packed into
  single ints (distance shifted above the node id) for cheap comparisons.

Distances live in one shared list; each search records the nodes it first
reaches and resets exactly those afterwards, so many-source cases never pay
for a fresh N-entry list per source.  All arithmetic is exact integer math,
so answers past 2**53 stay correct.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def search_heap(adj, dist, marks, source, wanted, shift, mask, w_shift, w_mask):
    """Packed-entry Dijkstra; returns the list of nodes it touched.

    Adjacency entries pack (target, weight) into one int as
    ``target << w_shift | weight``; heap entries pack (distance, node) as
    ``distance << shift | node``.
    """
    touched = [source]
    dist[source] = 0
    heap = [source]
    push = heappush
    pop = heappop
    while heap:
        entry = pop(heap)
        node = entry & mask
        d = entry >> shift
        if d != dist[node]:
            continue
        if marks[node]:
            wanted -= 1
            if not wanted:
                break
        for packed in adj[node]:
            nxt = packed >> w_shift
            nd = d + (packed & w_mask)
            if nd < dist[nxt]:
                if dist[nxt] == INF:
                    touched.append(nxt)
                dist[nxt] = nd
                push(heap, (nd << shift) | nxt)
    return touched


def search_dial(adj, dist, marks, source, wanted, max_w, w_shift, w_mask):
    """Dial's algorithm with a circular bucket array of max_w + 1 slots."""
    size = max_w + 1
    buckets = [[] for _ in range(size)]
    touched = [source]
    dist[source] = 0
    buckets[0].append(source)
    pending = 1
    cur = 0
    slot = 0
    while pending:
        bucket = buckets[slot]
        if not bucket:
            cur += 1
            slot += 1
            if slot == size:
                slot = 0
            continue
        node = bucket.pop()
        pending -= 1
        if dist[node] != cur:
            continue
        if marks[node]:
            wanted -= 1
            if not wanted:
                break
        for packed in adj[node]:
            w = packed & w_mask
            nxt = packed >> w_shift
            nd = cur + w
            if nd < dist[nxt]:
                if dist[nxt] == INF:
                    touched.append(nxt)
                dist[nxt] = nd
                buckets[(slot + w) % size].append(nxt)
                pending += 1
    return touched


def search_levels(adj, dist, marks, source, wanted, w_shift):
    """Breadth-first levels for uniform weights; dist holds hop counts."""
    touched = [source]
    dist[source] = 0
    frontier = [source]
    depth = 0
    while frontier:
        nxt_frontier = []
        append = nxt_frontier.append
        nd = depth + 1
        for node in frontier:
            if marks[node]:
                wanted -= 1
                if not wanted:
                    return touched
            for packed in adj[node]:
                nxt = packed >> w_shift
                if dist[nxt] == INF:
                    dist[nxt] = nd
                    touched.append(nxt)
                    append(nxt)
        frontier = nxt_frontier
        depth = nd
    return touched


def solve(numbers):
    """Answer every query in one parsed case; returns a list of ints."""
    n, m, q = numbers[0], numbers[1], numbers[2]
    edge_end = 3 + 3 * m
    answers = [-1] * q
    if q == 0:
        return answers
    query_nums = numbers[edge_end:edge_end + 2 * q]
    if m == 0:
        for i in range(q):
            if query_nums[2 * i] == query_nums[2 * i + 1]:
                answers[i] = 0
        return answers

    adj = [[] for _ in range(n)]
    edge_nums = numbers[3:edge_end]
    weights = edge_nums[2::3]
    max_w = max(weights)
    min_w = min(weights)
    w_shift = max(1, max_w.bit_length())
    w_mask = (1 << w_shift) - 1
    for u, v, w in zip(edge_nums[0::3], edge_nums[1::3], weights):
        adj[u].append((v << w_shift) | w)

    groups = {}
    for idx in range(q):
        s = query_nums[2 * idx]
        group = groups.get(s)
        if group is None:
            groups[s] = [(query_nums[2 * idx + 1], idx)]
        else:
            group.append((query_nums[2 * idx + 1], idx))

    dist = [INF] * n
    marks = bytearray(n)
    shift = max(1, (n - 1).bit_length())
    mask = (1 << shift) - 1
    uniform = min_w == max_w

    for source, group in groups.items():
        targets = list({t for t, _idx in group})
        if len(targets) == 1 and targets[0] == source:
            for _t, idx in group:
                answers[idx] = 0
            continue
        if not adj[source]:
            for t, idx in group:
                if t == source:
                    answers[idx] = 0
            continue
        for t in targets:
            marks[t] = 1
        if uniform:
            touched = search_levels(adj, dist, marks, source, len(targets),
                                    w_shift)
            scale = max_w
        elif max_w <= 64:
            touched = search_dial(adj, dist, marks, source, len(targets),
                                  max_w, w_shift, w_mask)
            scale = 1
        else:
            touched = search_heap(adj, dist, marks, source, len(targets),
                                  shift, mask, w_shift, w_mask)
            scale = 1
        for t in targets:
            marks[t] = 0
        if scale == 1:
            for t, idx in group:
                d = dist[t]
                if d != INF:
                    answers[idx] = d
        elif scale == 0:
            for t, idx in group:
                if dist[t] != INF:
                    answers[idx] = 0
        else:
            for t, idx in group:
                d = dist[t]
                if d != INF:
                    answers[idx] = d * scale
        for node in touched:
            dist[node] = INF
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = (os.environ.get("MAKEFUN_OUTPUT_DIR")
               or os.environ.get("OUTPUT_DIR") or "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    in_name = None
    for name in names:
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None and len(names) == 1:
        in_name = names[0]
    if in_name is None:
        return
    with open(os.path.join(in_dir, in_name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = solve(numbers) if len(numbers) >= 3 else []
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    stem = in_name[:-3] if in_name.endswith(".in") else in_name.rsplit(".", 1)[0]
    text = "\n".join(map(str, answers))
    if text:
        text += "\n"
    with open(os.path.join(out_dir, stem + ".out"), "wb") as handle:
        handle.write(text.encode())


if __name__ == "__main__":
    main()
