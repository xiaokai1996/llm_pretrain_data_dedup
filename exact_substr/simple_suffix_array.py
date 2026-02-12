
def build_sa(S):
    """
    Construct Suffix Array for sequence S (string or list of integers).
    Returns a list of integers SA where SA[i] is the starting index of the i-th lexicographically smallest suffix.
    """
    n = len(S)
    sa = list(range(n))
    # Simple O(N^2 log N) construction - sufficient for small datasets in the demo
    sa.sort(key=lambda i: S[i:])
    return sa

def build_lcp(S, sa):
    """
    Construct LCP array using Kasai's algorithm.
    S: the sequence (string or list of ints)
    sa: the suffix array of S
    Returns LCP array where lcp[i] is the length of the longest common prefix between suffix sa[i-1] and sa[i].
    lcp[0] is undefined (usually 0).
    """
    n = len(S)
    rank = [0] * n
    for i in range(n):
        rank[sa[i]] = i
    
    lcp = [0] * n
    h = 0
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and S[i + h] == S[j + h]:
                h += 1
            lcp[rank[i]] = h
            if h > 0:
                h -= 1
    return lcp

# Alias for compatibility if needed, though we will change the call site.
sais = build_sa
lcp = build_lcp
