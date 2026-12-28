"""Restore the supplied lossless atmospheric grid. Run with Python 3.11+."""
from pathlib import Path
import hashlib
import os
import tempfile

here = Path(__file__).resolve().parent
grid = here.parent / 'output2/ray_wave_oneway/mhz10_v1/env/grid_0125.npz'
expected = "5fa4387101beaac053faa3093bfabcf63b3b5ac3ff3501c4f342d0a7ca275471"
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

if grid.exists():
    if digest(grid) != expected:
        raise SystemExit("Different existing grid. Please restore in a separate clean checkout.")
else:
    grid.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=grid.parent, delete=False) as f:
        temp = Path(f.name)
        for part in ['grid_0125.npz.part00', 'grid_0125.npz.part01', 'grid_0125.npz.part02', 'grid_0125.npz.part03']:
            f.write((here / part).read_bytes())
    if digest(temp) != expected:
        temp.unlink()
        raise SystemExit("Grid failed verification. Please check the snapshot files.")
    os.replace(temp, grid)
print("Verified grid", grid.stat().st_size)
