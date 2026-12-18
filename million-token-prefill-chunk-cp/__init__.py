"""Million-Token Prefill Chunked Context Parallelism (CP) Lab.

Investigates joint Context Parallelism + Chunked Prefill + Striped/Zig-Zag
Attention load-imbalance bounds at 512K-4M tokens with 0%-80% prefix cache hits
on 8x-64x B200 clusters.
"""
