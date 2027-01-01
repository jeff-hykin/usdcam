# usdcam

Render a USD stage from a camera pose, offscreen, with [wgpu](https://wgpu.rs) (Metal on macOS, Vulkan or GL on Linux, Mesa's lavapipe when there is no GPU). You get RGB, depth and per-pixel body, object and class ids, through a pinhole or an OpenCV-distorted lens. Use it to see what a scene looks like from one spot without running a simulator.

It reads USD with the pure-Rust [openusd](https://crates.io/crates/openusd) crate, so you don't need Pixar's USD, Python or a display.

## Install

```sh
cargo install usdcam            # the CLI
cargo add usdcam --no-default-features   # the library alone (no clap)
```

## CLI

```sh
# One image, looking from an eye at a target (z up by default)
usdcam render scene.usda --eye 4,-4,2 --target 0,0,0.5 -o out.png --depth depth.png

# A world-from-camera matrix (row-major, OpenCV optical axes: x right, y down, z forward)
usdcam render scene.usda --matrix '[[1,0,0,0],[0,0,1,-6],[0,-1,0,0.6],[0,0,0,1]]'

# A real camera's lens: intrinsics and distortion, or a ROS CameraInfo as JSON
usdcam render scene.usda --width 1280 --height 800 \
    --intrinsics 612.8,612.8,646.4,406.8 --distortion -0.0329,0.0358,0.0004,0.0004,-0.0127 ...
usdcam render scene.usda --camera-info camera.json ...

# Many poses, one JSON object per stdin line, loading the stage once
#   {"name": "a", "T_world_cam": [[...4x4...]]}
#   {"eye": [x,y,z], "optical": [[x axis], [y axis], [z axis]]}
#   {"eye": [x,y,z], "target": [x,y,z], "up": [0,0,1]}
usdcam poses scene.usda --out-dir renders --depth < poses.jsonl
usdcam poses scene.usda < poses.jsonl > frames.rgb   # raw RGB8 per pose on stdout, no --out-dir
```

`--look` and `--style` take JSON (inline or a file) for any field of `Look` and `Style`. `--agx-lut` loads Blender's own AgX tables (an `.npz` of `lut`, `rec709_to_egamut`, `log2_range`) in place of the built-in fit.

## Library

```rust
use usdcam::{Camera, Lens, Look, Pose, Stage};

let stage = Stage::open("scene.usda", &Look::default(), &Default::default())?;
let mut camera = Camera::new(&stage, Lens::from_fovy(640, 480, 60.0), Look::default())?;
let pose = Pose::look_at([4.0, -4.0, 2.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
camera.render(&pose)?.save_png("out.png")?;      // Rgb { width, height, data: Vec<u8> }
let depth = camera.render_depth(&pose)?;         // meters along the optical axis (a fisheye: along each ray), 0 = nothing
let car = stage.scene.semantics.class_name(depth.classes[0]); // and each pixel's object and class (0 = none)
# Ok::<(), String>(())
```

Lower down, `scene::load` takes a `body_of` callback that groups gprims into bodies, and `render::Renderer::render` poses each moving body per frame. A simulator uses this to draw its bodies where its physics puts them.

## Speed

Loading composes the stage once. The result (triangles, materials, lights) is cached on disk, and reused while every layer file keeps its size and modification time. Textures are decoded and mipmapped on every core. On a city-block scene (560 layers, 6,180 materials, 1,069 textures), an M5 Max takes about 2.5 s from start to the first frame on a warm cache (14 s cold), then about 0.045 s per 1280x800 frame. Each part's triangles are stored indexed (about 0.6 GB for that scene; instances are stored flattened, which is why it is not smaller than the USD), and the cache directory is kept under 16 GB (a street's lighting bake alone is about 3.5 GB) by deleting the least recently used scene or bake (`USDCAM_CACHE_MAX_GB` sets another cap). Set `USDCAM_CACHE=off` to turn the cache off, or set `USDCAM_CACHE=<dir>` to move it. The default location is `$XDG_CACHE_HOME/usdcam` or `~/.cache/usdcam`.

A large map (a stage whose regions are payloads, as `examples/city.rs` writes) is read a region at a time, each region cached on its own. `cache::cook` also keeps such a map on disk as cells for streaming: a base (all but the payloads, with any region spanning more than 3 times the median region) and a file per region, and an index of the cells' bounds and neighbors, the map's lamps and its objects and classes. Objects keep their ids whichever cells are read and when a changed region is cooked again. A stage without payloads is cut into a grid instead (`scene::split_grid`: each gprim to the cell holding its middle; what is larger than a cell or moves stays in the base).

With `Look::partition` set (or by default for a map of 256 regions or more), `Stage::open` keeps only the cooked base and index in memory and a camera draws the cells near it, as Unreal's World Partition does: a cell joins once a camera is within `loading_range` meters of it (256), read and made ready on a worker thread (which takes the cell nearest a camera first, its queue judged again each frame, and drops a cell no camera is in range of any more) and joining the nearest first, about `budget_megabytes_per_frame` (16) a frame, and leaves once every camera is past `unload_factor` (1.25) times that. Each camera is a source with its own settings: one made with `another` and a `Look::partition` of its own streams the cells in its own range. The first frame and every depth image wait for the cells in range. In a baked map each cell has a bake of its own, made the first time it joins and kept in the cache: its own surfaces lit against the base and its neighbors (so a lamp's light and a building's shadow cross its borders as the whole map's bake has them), its pages streamed into the atlas's slots with the base's (a large map's pages 2048 texels wide, 64 slots), the nearest the cameras first, and let go as it leaves, and its still geometry cast into the lamps' kept shadows while it is in the world (the base's own surfaces keep the base's bake, made without the cells); its materials, textures and repeated meshes are shared with the base and the other cells, and all it brings goes when it leaves. A reflection cube within `Reflections::recapture_distance` (36 m) of a cell joining or leaving is drawn again (time-sliced, the old one reflected meanwhile; a large map's cubes are not kept on disk), and the segmentation and depth probe adds and drops a cell's geometry on its own device as cells come and go. Past the loading range a cell is drawn as its proxy (an HLOD, `Partition::proxies`, on by default): its still geometry merged and simplified when the map is cooked (clustered `proxy_across` (16) to its largest side) and colored by one small texture seen from above (`proxy_texels` (32) on a side), kept in the index; the proxy is hidden on the frame its cell joins and shown on the frame it leaves, so a cell is never missing nor drawn twice. Proxies are not in depth or segmentation images.

## Streaming and several cameras

`Camera::render_into(&pose, &mut rgb)` starts drawing a pose and hands back the frame started on the call before (one frame of latency, no allocation per frame). The GPU draws one frame while you handle the last. `camera.another(lens, look, &agx)` makes a second camera on the same stage and GPU, sharing the scene's buffers and textures. `Rig::new(vec![front, rear])` draws them all in one submit, each with its own culling, occlusion and readback. At 1920x1080 through a distorted lens on the city-block scene, an M5 Max draws one camera at about 58 fps (p50 13.6 ms) and two at about 35 fps each.

For a video encoder, `Camera::with_format(.., Format::Nv12)` (or `Format::I420`) hands back 4:2:0 YUV converted on the GPU (BT.601 limited range), so no CPU color conversion is needed.

Geometry that repeats (a library model placed many times) is stored once and drawn instanced. A prim with a `lod` variant set has every variant read (each from its model, once), and each view draws the variant its size on screen calls for: the stage's selected variant up close, a coarser one each time it shrinks by half below `Look::lod_pixels` (60), with hysteresis so it does not flicker. A coarser variant is drawn with its model's own materials (a primvar reader in them still reads the placement's primvars, such as a car's `primvars:body_color`), unless the stage binds the selected variant to materials outside the prim; then it is drawn all in the one covering most of the selected variant. On the city-block scene that is 2.9M distinct triangles placed 142,825 times; one 1080p camera through a distorted lens draws at about 115 fps and two at about 59 fps each on an M5 Max.

## Drawing at a time: interpolation

A simulator publishes at its own rate; a camera draws at another. Push each moving thing's timestamped state into a `Timeline` whenever the simulator publishes (pose, linear and angular velocity in world axes, accelerations if you have them), then draw at any time `now`; each body and camera is carried to `now` by an `Interpolator` you pick, and its `Motion` there (pose, velocity, acceleration as drawn) stays readable afterwards, for effects such as motion blur.

```rust
use usdcam::{Kind, Predict, Prediction, Predictor, State, Timeline};

let mut timeline = Timeline::default(); // linear, lead at most 0.1 s, a new state blended in over 1.2 steps
timeline.set_kind(Kind::Camera, Predictor::new(Prediction { predict: Predict::Hermite, ..Default::default() }));
timeline.update_bodies(sim_time, bodies.iter().map(|b| (b.index, State::moving(b.position, b.rotation, b.velocity, b.angular_velocity))));
timeline.update_camera(sim_time, 0, State::moving(eye, optical_rotation, eye_velocity, eye_angular_velocity));
let ready = renderer.render_into_at(&mut timeline, 0, now, &mut rgb)?; // Camera, Rig: render_at / render_into_at
let blur = timeline.motion(Kind::Body, 3).map(|m| m.velocity);
```

Body ids are the body indices `Renderer` poses (the `HashMap<usize, Mat4>` its pose-based calls take); camera ids are yours (a `Rig`'s camera i is id i). The built-in `Predictor` holds (`Off`), or carries a state forward `Linear`ly, `Quadratic`ally or along the `Hermite` cubic through the last two states, for at most `predict_max_s`, optionally damped (a carried dt becomes τ(1 − e^{−dt/τ})); when a new state disagrees with where the states before would draw a thing now, the difference is blended away over `catch_up` times the simulator's mean step (measured over the last 2 s). Any `FnMut(id, kind, &History, now) -> Motion` is an interpolator too, set for everything, per kind or per id. The pose-based calls are unchanged.

## GPU memory and streaming

Every memory limit is a field of `Look::memory` (`usdcam::Memory`; sizes in megabytes), set in code or as `--look '{"memory": {"stream_distance": 80}}'`. They belong to the machine and the run, not the stage. The first camera on a stage sets them; cameras made from it with `another` share its GPU.

| Field | Default | What it sets |
|---|---|---|
| `stream_distance` | 0 (off) | Geometry streaming: a still mesh is on the GPU only while some camera is within this many meters of it. Each camera (robots far apart) keeps what is near it. |
| `stream_keep` | 1.25 | A streamed mesh leaves once every camera is this many times `stream_distance` away. |
| `stream_rejudge` | 0.05 | The share of `stream_distance` a camera moves before what is near is judged again. |
| `stream_area` | 0.5 | Meshes come back an area at a time (this share of `stream_distance` on a side), so a GPU buffer holds one area's and is freed once cameras leave it. |
| `stream_load_megabytes` | 8 | Meshes put back on the GPU a frame (all near ones on the first frame). |
| `mesh_buffer_megabytes` | 8 | GPU buffers meshes share while geometry streams; 0 uses Bevy's own (up to 512, every mesh in one, never freed). |
| `gpu_block_min_megabytes`, `gpu_block_max_megabytes` | 8, 64 | Blocks GPU memory is taken from the driver in. A block goes back only once all in it is freed (wgpu's own default is 128-256). |
| `texture_streaming` | true | Textures as fine as the nearest camera sees them (`USDCAM_TEXTURE_STREAMING=0` also turns it off). |
| `texture_budget_megabytes` | 0 (no limit) | GPU memory streamed textures may take, the nearest kept finest (`USDCAM_TEXTURE_BUDGET_MB` overrides it). |
| `texture_densest`, `texture_cell` | 0.05, 8 m | A mesh's texture level is judged by its densest 5% of area, in cells this many meters on a side. |
| `upload_batch_megabytes` | 256 | Textures handed to the GPU an update while loading and streaming. |
| `upload_piece_megabytes` | 64 | An image at least this large is written to the GPU this much at a time. |

By default a camera draws as games like GTA V do at their usual settings: one sample a pixel (`Look::samples` 1) with FXAA over the finished image (`Look::fxaa`), no contact shadow (`Look::contact_shadows` off: the stage's `dimos:look:contactShadow` is not drawn), lamps within 25 m of a camera (`Look::lamp_distance`), and the two lamps nearest the camera casting shadows (`dimos:look:lampShadows`, 2). On an RTX 5070 laptop (one 1080p camera, the night street with 216 moving bodies) this draws at 271 fps; four samples, contact shadows and 40 m lamps at 173.

`Look::lamp_distance` (default 25; 0: off) leaves out lamps farther than that from every camera, as games draw lights only so far: on a map with more lamps than a view needs (a 3 x 3 grid of the street, 198 lamps, 2 cameras on an M5 Max) 150 m took 40 fps to 50. A lamp fades in over `Look::lamp_fade` meters inside that distance (default 10; 0: on at once), so lamps come on gradually as a camera nears rather than popping on.

`Look::bloom_size` (512) sets the largest picture bloom spreads light in: smaller is cheaper, its glow coarser.

`Look::parallel_systems` (false) runs Bevy's systems in parallel on its pool threads. Off, every schedule runs on the drawing thread: in parallel the drawing thread spent 70-80% of a frame parked waiting for pool threads to take each system, which a busy machine delays; on its own thread it is busy ~87% of a frame instead. Live in the dimos M20 sim (M5 Max, 2 cameras at 1080p, 14 people and 6 cars) the last 3 minutes of two runs gave 56.8 and 53.2 fps a camera (frame interval p95 26 and 31 ms) against 53.5 and 53.0 fps (p95 30 ms) in parallel, within the runs' own spread; paced at 60 Hz alone both draw a frame in 7.6 ms at the median and 15 ms at p95. Images are the same either way.

`Look::pipelined_rendering` (true) draws a rig's streamed frames (`Rig::render_into`) as Bevy's pipelined rendering does: Bevy's render app draws a frame on a thread of its own while the next call makes the next frame ready (usdcam's per-frame work and Bevy's main schedule), and the frame's readback is submitted once it is drawn, so frames come back two calls after they are started, not one (`render_into` hands back none on the first two calls). While anything settles (the first frames, pipelines compiling, the environment map, still shadows, reflection cubes, pages) frames are drawn on the calling thread and drawn again as needed, as with it off; a frame drawn behind that turns out to need drawing again goes out as drawn, and the next is drawn on the calling thread. Images are as with it off.

`Look::frames_in_flight` (1) is how many frames are drawing at once while frames are drawn behind: the frames a rig hands back are those started this many calls before, plus one (1: two calls before, as above). More lets the GPU keep drawing through a late call on a busy machine instead of waiting on the drawing thread, at one more frame period of latency each (a 60 Hz camera: ~17 ms more between a pose going in and its image coming out, which matters for a robot steering by the image). Each one takes one more readback buffer a camera (a 1080p NV12 frame: ~3 MB). Images are as with 1.

`Look::light_clusters` ([512, 8]) is how many screen tiles (and depth slices) a view's lamps are sorted into, on the CPU each frame (Bevy's GPU clustering drops lamps pointing straight down). Bevy's own [4096, 24] took 17% of the drawing thread in the live M20 sim; at [512, 8] the main world and extract take 1.2 ms of a frame against 1.7 ms (2 cameras at 1080p, M5 Max; a lamp's light is the same, a tile only lists more lamps to test), and images are byte for byte the same on the street and the live sim's world. Frame rates were within the runs' spread either way: the GPU, not this, bounds them standalone.

`Look::bake` (`usdcam::Bake`) sets how the light bake (the stage's `dimos:look:bake`) is made: `sky_rays` (32), `bounces` (2: past the second each path goes on one ray a bounce), `bounce_rays` (8), `second_bounce_rays` (4), `page_size` (4096), and `texels_per_meter` / `lamps_per_texel` over the stage's own. More rays and bounces bake smoother, fuller light and take longer; a bake with other settings is a new bake (cached on its own).

The bake runs on the GPU wherever it has hardware ray queries (`gpu`, on by default: Metal on Apple silicon, Vulkan on recent NVIDIA), and on the CPU otherwise; both give the same light (to within half a percent, checked by `tests/bake.rs`). A street at full quality bakes in about 45 s on an RTX 5060 Ti and 100 s on an M5 Max (its CPU takes several times as long). `bounce_clamp` (4) caps each texel's brightest bounce sample at that many times the mean of its others, so a ray landing beside a lamp does not leave a bright speck.

For maps larger than one GPU's light atlas (16 pages), `stream_pages` keeps the bake's full detail: each page is written to disk as it is lit, and the 16 pages nearest the cameras are loaded on a thread as the cameras move. Four streets at full quality (101 pages) bake in about 8 minutes on an M5 Max's GPU, and render with about 4 GB of memory. `pages_at_once` and `texels_at_once` set how much the bake holds in memory at once.

The log line `GPU memory of images and meshes` reports what images and meshes take after the first frame and again after geometry streams.

## What it renders

- **Composition** (through openusd): sublayers, references, payloads, inherits, variant selections (such as `lod`), instanceable prims (drawn through their instance proxies), `.usda`, `.usdc` and `.usdz`.
- **Gprims**: `Mesh` (polygons as fans, `leftHanded` orientation, `normals` with vertex, faceVarying or uniform interpolation, `primvars:st` with or without indices, baked `primvars:ao` multiplying the ambient light, and a `primvars:displayColor` that varies per vertex, face or corner drawn as such), `Cube`, `Sphere`, `Cylinder`, `Capsule` and `Plane` (with `axis`). Every face is drawn double-sided.
- **Hidden**: `purpose` guide or proxy, `visibility` invisible (inherited), `primvars:displayOpacity` 0 (for example, colliders), and `mjc:group` outside `Style::drawn_groups`.
- **Materials**: `UsdPreviewSurface` diffuseColor as a value or as a `UsdUVTexture` file (sRGB, or raw when `sourceColorSpace = "raw"`), roughness, opacity (blended below 1), emissiveColor, and a `UsdPrimvarReader_*` feeding diffuseColor or a texture's scale. Textures on emissiveColor (a glow per texel) and occlusion (the ambient light reaching each texel, from red) are drawn too. A reader can read an instance's own `primvars:<name>_color`, inherited from an ancestor. Without a material, it uses `displayColor` and `displayOpacity`.
- **Physical materials**: a material that authors `metallic` or a normal, roughness or metallic texture is shaded with GGX specular (Trowbridge-Reitz, height-correlated Smith, Schlick's Fresnel) from the sun, the lamps and the dome (the dome's texture reflected, blurred by roughness), with no diffuse from metal. Tangent-space normal maps need no authored tangents: the texture's frame comes from screen-space derivatives. Textures honour their `scale` and `bias`, the channel they feed (`outputs:r`...), `wrapS`/`wrapT` (repeat, clamp, mirror, black) and a `UsdTransform2d` on their `st`. Other materials keep MuJoCo's Phong, so a stage without these inputs draws as before.
- **Lights** (UsdLux), as Blender 5.1 imports them and Cycles renders them: the brightest `DistantLight` is the sun, and casts a shadow map; every other `DistantLight` lights the stage unshadowed. `DomeLight` / `DomeLight_1` give ambient light and the sky, with a latlong HDR texture and `poleAxis`. `RectLight`, `DiskLight` and `SphereLight` are point lamps, with `shaping:cone:angle` and `softness`; `dimos:look:lampShadows` selects how many cast shadows. All of them use intensity, exposure, color, `normalize` and diffuse. Lamps light the stage unless `dimos:look:sceneLamps` is off. If the stage has no lights, a headlight lights it. `lampShadowRange` is now a compatibility no-op: full-range lamp shadows avoid the clamp's Metal rendering corruption but draw more geometry and can reduce frame rate.
- **RenderSettings**: the camera's exposure (`exposure`, `exposure:time`, `exposure:iso`, `exposure:fStop`, `exposure:responsivity`). The tone map comes from `omni:rtx:post:tonemap:op` or `dimos:look:toneMap` (agx, neutral, filmic, linear, none). The look comes from `dimos:look:agxContrast`, `dimos:look:agxSaturation` and `dimos:look:vignette`. `dimos:look:sceneLamps` says whether lamps light the stage.
- **Output**: `Look::samples` multisamples a pixel (1, 2 or 4), and `Look::fxaa` smooths edges over the finished image (FXAA), AgX (Blender's "AgX Base sRGB") or Khronos PBR Neutral tone mapping to 8-bit sRGB, depth along the optical axis or, for a fisheye, along each ray (f32 meters, or a 16-bit millimeter PNG), and per-pixel body ids.
- **Segmentation**: `Depth::objects` and `Depth::classes` give each pixel its object and class (0 for none), named by `Scene::semantics` (each object's prim path and class, each class's name). An object is the nearest prim above a gprim with a class label (UsdSemantics `token[] semantics:labels:class`, with `SemanticsLabelsAPI:class`; or Isaac Sim's older `semantic:Semantics`), else the nearest `kind = "component"` below the stage's top prim, else the outermost prim named as a thing and its number (`car_obj0272` is a `car`, `trash_can_12` a `trash_can`), else the gprim itself. The name rule is a guess; a label always wins.
- **Reflections of the stage**: `Look::reflections` (`usdcam::look::Reflections`, on by default; `None` reflects the sky alone) draws a cube of the stage at the middle of each 12 m ground cell around a camera, at the camera's height, once: those next to the cameras before the first frame, the rest two cells ahead of a camera a face a frame alongside its frames (as games time-slice live reflection probes), so no frame waits on one, and each cube is kept on disk with the bake (under its key) and read back on the next run instead of drawn; shiny surfaces in the cell reflect it (blurred by roughness) instead of the sky alone. Reflections of things near a surface are slightly misplaced (seen from the cell's middle), the moving bodies are in a cube as they stood when it was drawn, and splats are not. Each camera reflects the cube nearest it (as games use a camera's nearest probe): about 1% of the frame rate (two M20 fisheyes at 1080p on an RTX 5070 laptop: 40.9 to 40.4 fps a camera), and a camera's reflections change as it enters a new cell. `Reflections::blend` has each surface blend its cells' cubes instead (Bevy's light probes: smooth across cells, about 8%). A face's view a frame more while cubes are being drawn.
- **Lenses**: pinhole intrinsics (fx, fy, cx, cy) and OpenCV distortion (k1, k2, p1, p2, k3, k4, k5, k6), so `plumb_bob` and `rational_polynomial` both work, or OpenCV's fisheye model (`Lens::model`: `equidistant`, k1 to k4), read from a ROS CameraInfo's `distortion_model`. A distorted image is drawn as a larger pinhole image and resampled; a fisheye seeing past about 70° off its axis is drawn instead as views along a cube's faces around the camera (each cropped to what the lens sees), so it has no edge, past 180° too. A face showing under 3% of the image is folded into the next face over, so the M20's 1920x1080 fisheyes (about 156° across) draw as 3 views each. A face has the lens's detail at its middle and up to twice it across at its edges: `Look::fisheye_face_scale` (0.8 by default) draws them at a share of the lens's focal length: 36% fewer pixels at 0.8, about 2 dB less PSNR than 1 — the M20's front lens at 1080p on an RTX 5070 laptop draws at 57 fps a camera at 1 and 78 at 0.8.
- **Depth of field**: `Look::focus` (`usdcam::look::Focus`: distance, f-stops, sensor height) blurs what is nearer or farther than the focus as a thin lens of the camera's focal length would, and `Camera::set_focus(meters)` moves the focus from the next frame.

## Gaussian splats

Splats are read into `Scene.splats` (one `SplatCloud` per prim, in the prim's world frame), and drawn by the Bevy backend (usdcam 0.2).

- **USD**: a `ParticleField3DGaussianSplat` prim (UsdVol, OpenUSD 26.03). Its float or half `positions`, `orientations`, `scales` (linear), `opacities` (linear), `radiance:sphericalHarmonicsDegree` and `radiance:sphericalHarmonicsCoefficients` are read with the schema's defaults and length rules.
- **A .ply from USD**: any `Xform` or `Scope` with `asset usdcam:splats = @scene.ply@` brings that 3DGS .ply (binary little-endian: `f_dc_*`, `f_rest_*`, `opacity` as a logit, `scale_*` as logs, `rot_*` real first), placed by the prim's transform. The .ply is watched like a layer for the scene cache.
- **A .ply alone**: `Stage::open("scene.ply")` gives a stage of just its splats.

The color is 3DGS's: 0.5 plus the harmonics, seen along the ray to the splat in the cloud's own frame (`splat::sh_color`).

## What it doesn't render (yet)

- `PointInstancer`, `BasisCurves`, `Points`, `Cone`, `NurbsPatch`, subdivision surfaces (drawn as their control mesh), `GeomSubset` materials, skinning (UsdSkel), and time samples (only the default time is drawn).
- In UsdPreviewSurface: the specular workflow, opacityThreshold, displacement, a texture on opacity, and occlusion read from other than a texture's red channel. A material's textures share one `UsdTransform2d` (the first one found).
- Light color temperature, `CylinderLight`, `PortalLight`, IES profiles, area-light shape (lamps are points), exact mirrors (reflections of the stage are from cubes per cell, see above), global illumination and transparency sorting.
- `UsdGeomCamera` prims as the view. You give the camera pose yourself.
- MDL, MaterialX and other non-preview materials (such a gprim gets its displayColor).

## Example scene

[tests/fixtures/scene.usda](tests/fixtures/scene.usda) is a small stage with a ground, a red box, a blue ball, a guide collider that is never drawn, an instanced post tinted through a primvar reader, a sun, a dome and RenderSettings. Try:

```sh
usdcam render tests/fixtures/scene.usda --eye 0,-6,1.5 --target 0,0,0.5 -o fixture.png
```

## Platforms

macOS (Metal) and Linux (Vulkan, or GL). On a Linux machine with no GPU, install Mesa's lavapipe (`mesa-vulkan-drivers`), and wgpu draws on the CPU.

## License

Apache-2.0. This code was first written for [dimos](https://github.com/dimensionalOS/dimos)'s simulated cameras, Copyright 2026 Dimensional Inc.

### Automotive finish and directional sky

UsdPreviewSurface scalar `clearcoat` and `clearcoatRoughness` feed Bevy's dielectric clearcoat lobe (zero coat remains the default). `dimos:look:directionalSky = true` on RenderSettings keeps the dome's filtered directional diffuse irradiance instead of replacing it with the legacy uniform ambient. This is opt-in: existing scenes retain their lighting. It does not bake scene reflections or add indirect bounce lighting.
`dimos:look:ambientFill` (0–1, default 0) adds a bounded fraction of the dome mean as fill; useful as an explicit approximation while indirect light is not baked. It is not global illumination.
