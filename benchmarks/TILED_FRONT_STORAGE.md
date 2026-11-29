# Tiled frontal storage experiment

Independent of the memory-arena branch; base is the production blocked signed batch configuration.
Default remains the original row-packed lower triangle. Enable with
`--ldlt-front-tile-size 16|32|64`. Fresh fronts/contributions with width >=96 use
lower-triangular tile packing, with full square row-major tiles; smaller fresh
buffers stay row-packed. Inherited tails preserve both storage layout and origin.

All tile starts and physical tile rows have 64-byte alignment. The signed
Schur update groups active indices by physical tile, packs L/R once per
flush, then traverses physical lower tiles. AVX2/FMA 4x8 and 4x4 rectangles
handle contiguous active columns, with smaller/scalar paths for holes,
diagonal boundaries and tails. No conversion to a full dense matrix is used.
The tile path replaces the packed Schur kernel when the front is tiled.

Extend-add and contribution copy account for both source and destination tile
boundaries. Original pivot thresholds, signed batches, 2x2 pivot handling,
rank/inertia tests and persistent factor format are unchanged.
Full diagonal tiles and padded edge tiles incur extra storage; diagnostics
`tile_storage_entries` and `tile_storage_logical_entries` sum the physical
storage sizes and corresponding row-packed sizes over visits to tiled fronts
(including inherited buffers), not peak memory or allocations.

Run the paired benchmark with the same binary and current defaults:
```sh
for size in 16 32 64; do
  python3 benchmarks/ldlt.py benchmark/indefinite/haken.mtx.zst \
    --threads 1 --ordering nd --cpu 0 --rounds 8 --warmups 2 \
    --metric cpu --tiled-front-ablation "$size"
done
```

## Tile-major transfers (second experiment)

Both extend-add and contribution copy now share a transfer plan built in O(n)
from two sorted index maps. Group pairs are split at both physical tile
boundaries. Row and column offsets are precomputed, contiguous runs use
vector add or bulk copy, and aligned complete off-diagonal tiles are handled
as a single span. Diagonal groups preserve the lower triangle. The original
row traversal remains selectable with `--ldlt-legacy-tile-transfer`, with
all other settings held fixed.
