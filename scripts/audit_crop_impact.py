"""Quantify and visualize bounding-box impact for candidate bottom crops."""
from gan_v2 import standalone

if __name__ == "__main__":
    raise SystemExit(standalone(__doc__, "audit", "--kind", "crop"))
