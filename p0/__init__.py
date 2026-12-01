"""P0 implementation-verification package (frozen theory: v3.14).

This package contains CPU-only reference implementations and tests used to
verify the P0 checklist of the frozen scheme-three (v3.14) theory. It does not
touch training code, GPUs, datasets or the experiment matrix.

Run:
    python -m pytest p0 -q
"""

__all__ = ["numerics", "adamw", "meta", "kkt", "projection", "t1a", "features"]
