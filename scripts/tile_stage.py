"""A large test map: a stage repeated on an N by N grid, for loading and streaming maps far larger than one street.

    python3 scripts/tile_stage.py street.usda 10 340 out.usda [--keep-once sky,look,moon,far,traffic,spawns]

Each tile references the stage's default prim, moved `spacing` meters from the last. Prims named by --keep-once
(the sky, the camera's look, the sun or moon, the backdrop, the traffic, the spawns) stay only in the first tile, so
the map has one sky and one sun. Writes a text layer with relative paths; the source's own layers are not copied.
--payload makes each tile (but the first) a payload with an extentsHint, so a renderer can compose only the tiles near
its cameras.
"""

import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("tiles", type=int, help="tiles on a side")
    parser.add_argument("spacing", type=float, help="meters between tiles")
    parser.add_argument("out")
    parser.add_argument("--root", default="dimpi5_loop", help="the source's default prim")
    parser.add_argument("--keep-once", default="sky,look,moon,far,traffic,spawns")
    parser.add_argument("--payload", action="store_true", help="tiles as payloads (loaded on demand), each with its extent")
    parser.add_argument("--extent", default="-162,-261,-5,102,68,22", help="a tile's extent, min x,y,z then max x,y,z")
    args = parser.parse_args()
    once = [name for name in args.keep_once.split(",") if name]
    arc = "payload" if args.payload else "references"
    lo, hi = [float(v) for v in args.extent.split(",")[:3]], [float(v) for v in args.extent.split(",")[3:]]
    source = os.path.relpath(os.path.abspath(args.source), os.path.dirname(os.path.abspath(args.out)))
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{args.root}"',
        f'    doc = "TEST ONLY (usdcam): {os.path.basename(args.source)} on a {args.tiles} x {args.tiles} grid, {args.spacing:g} m apart."',
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        # The first tile is the source's default prim itself, so its look, sky and spawns keep their paths.
        f'def Xform "{args.root}" (',
        f"    prepend references = @{source}@</{args.root}>",
        ")",
        "{",
    ]
    for row in range(args.tiles):
        for col in range(args.tiles):
            if row == 0 and col == 0:
                continue
            lines += [
                f'    def Xform "tile_{row}_{col}" (',
                f"        prepend {arc} = @{source}@</{args.root}>",
                "    )",
                "    {",
            ]
            if args.payload:
                lines += [f"        float3[] extentsHint = [({lo[0]:g}, {lo[1]:g}, {lo[2]:g}), ({hi[0]:g}, {hi[1]:g}, {hi[2]:g})]"]
            lines += [
                f"        double3 xformOp:translate = ({col * args.spacing:g}, {row * args.spacing:g}, 0)",
                '        uniform token[] xformOpOrder = ["xformOp:translate"]',
            ]
            for name in once:
                lines += [f'        over "{name}" (', "            active = false", "        )", "        {", "        }"]
            lines += ["    }"]
    lines += ["}", ""]
    with open(args.out, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
