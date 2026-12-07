"""Fleet Miner selection boundary.

Selection consumes precomputed normalized signals and embeddings. It must not
depend on transport/UI code, direct SQLite, detector/CLIP execution, or a
concrete vector-store adapter.
"""
