usdcam 0.2 (Bevy) gates before dimos switches, each checked on the 25-viewframe side-by-side (real | 0.1.7 | 0.2) and the 6 sim viewframes:

speed     2 cameras 1080p distorted >= 60 fps (stream_bench methodology, load < 10, load stated), p50/p99, load time, memory
outputs   depth (m along the optical axis) and per-pixel body id match 0.1.x within tolerance (tests); NV12/I420; Rig; render_into latency
brick     vf02/04/05/23/26 brick keeps its tint (0.1.7 drained it by reflecting the sky layer's bright floor band: groundAlbedo below the horizon)
roll-up   vf06 slats without black aliasing bands (mips, normal-map filtering, MSAA)
bench     vf26 no dark smear under the bench (SSAO / contact shadow radius)
cars      night: black car bodies near the photos (vf03/04/09/17/23: 44/21/26/-/26), white cars' lower bodies mid-grey, not black (vf13, vf16): the ground under them is lamp-lit
lamps     10 lamps at the street lamps' head points (look layer), pools vs photos (night_fit bins; vf21 centre 207)
leaves    alpha masks: tree_2 (Tree_1Mat, cutoff 0.111), tree_young_2, shrub_round (parked until this passes; tell the facade_detail agent), vf14/24/25
splats    a stage with a splat cloud draws, its depth composites with mesh depth (depth_from_positions)
