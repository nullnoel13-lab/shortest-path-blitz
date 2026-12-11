"""Shortest Path Blitz: exact Dijkstra solver for large sparse digraphs.

Grading I/O (per competition kit): read the single case in /input/<id>.in,
write answers to /output/<id>.out. If /input is absent or holds no .in file
(local testing), fall back to stdin -> stdout.

Case format: "N M Q", then M lines "u v w" (directed, 0 <= w <= 10^12,
nodes 0..N-1), then Q lines "s t". One answer per query: the exact minimum
total weight from s to t (arbitrary-precision int, may exceed 2^53), or -1
if t is unreachable.

Strategy: group queries by source so each distinct source costs one Dijkstra
run, not one per query; stop a run as soon as every distinct target asked
from that source is settled; reuse one distance array across sources,
resetting only the nodes a run actually touched (matters when there are
many sources over small components).

Representation choices below were benchmarked on the kit practice case plus
synthetic replicas of the disclosed hidden shapes (sparse, ties, repeated
pairs, many sources, chain, fan-out):
- Heap entries packed into one int (dist << bits | node) beat (dist, node)
  tuples when the heap is wide, but lose on chain-like graphs (M < N) where
  the heap stays near-empty and packing is pure overhead, so those keep
  tuples.
- Queries grouped as packed ints (target << 16 | index) beat a nested
  {target: [indices]} dict, except when Q is huge and pairs repeat, where
  the dict dedups targets as it groups; Q > 20000 uses the dict.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    """data: flat list of ints. Returns the answer text (LF-terminated)."""
    n, m, q = data[0], data[1], data[2]

    adj = [[] for _ in range(n)]
    i = 3
    end = 3 + 3 * m
    while i < end:
        adj[data[i]].append((data[i + 1], data[i + 2]))
        i += 3

    ans = [-1] * q
    # s == t answers 0 with no search, in both grouping modes.
    if q > 20000:  # packed mode below needs q <= 65536; this implies it
        groups = {}  # source -> {target: [query indices]}
        for qi in range(q):
            s = data[i]
            t = data[i + 1]
            i += 2
            if s == t:
                ans[qi] = 0
            else:
                g = groups.get(s)
                if g is None:
                    groups[s] = {t: [qi]}
                else:
                    lst = g.get(t)
                    if lst is None:
                        g[t] = [qi]
                    else:
                        lst.append(qi)
    else:
        groups = {}  # source -> [(target << 16) | query index]
        for qi in range(q):
            s = data[i]
            t = data[i + 1]
            i += 2
            if s == t:
                ans[qi] = 0
            else:
                g = groups.get(s)
                if g is None:
                    groups[s] = [(t << 16) | qi]
                else:
                    g.append((t << 16) | qi)

    dist = [INF] * n
    if m < n:
        # Chain-like: tuple heap entries.
        for s, g in groups.items():
            remaining = (
                set(g) if type(g) is dict else {p >> 16 for p in g}
            )
            touched = [s]
            dist[s] = 0
            heap = [(0, s)]
            while heap:
                d, u = heappop(heap)
                if d != dist[u]:
                    continue
                if u in remaining:
                    remaining.discard(u)
                    if not remaining:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        if dist[v] == INF:
                            touched.append(v)
                        dist[v] = nd
                        heappush(heap, (nd, v))
            _fill(ans, dist, g)
            for u in touched:
                dist[u] = INF
    else:
        # Wide heap: entries packed as (dist << bits) | node.
        bits = max(1, (n - 1).bit_length())
        mask = (1 << bits) - 1
        for s, g in groups.items():
            remaining = (
                set(g) if type(g) is dict else {p >> 16 for p in g}
            )
            touched = [s]
            dist[s] = 0
            heap = [s]
            while heap:
                e = heappop(heap)
                u = e & mask
                d = e >> bits
                if d != dist[u]:
                    continue
                if u in remaining:
                    remaining.discard(u)
                    if not remaining:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        if dist[v] == INF:
                            touched.append(v)
                        dist[v] = nd
                        heappush(heap, (nd << bits) | v)
            _fill(ans, dist, g)
            for u in touched:
                dist[u] = INF

    return "\n".join(map(str, ans)) + ("\n" if q else "")


def _fill(ans, dist, g):
    if type(g) is dict:
        for t, idxs in g.items():
            d = dist[t]
            if d != INF:
                for qi in idxs:
                    ans[qi] = d
    else:
        for p in g:
            d = dist[p >> 16]
            if d != INF:
                ans[p & 65535] = d


def main():
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open("/input/" + name, "rb") as fh:
                raw = fh.read()
            out = solve(list(map(int, raw.split())))
            with open("/output/" + name[:-3] + ".out", "w") as fh:
                fh.write(out)
    else:
        raw = sys.stdin.buffer.read()
        if raw.split():
            sys.stdout.write(solve(list(map(int, raw.split()))))


if __name__ == "__main__":
    main()
