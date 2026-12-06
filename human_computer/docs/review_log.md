# Anchor review

## V1

Initial four-frame review for the AND gate, Data Bus Avenue, command platform, and living motherboard. Review the flags and silhouettes at f060, cavalry and rank spacing at f180, readable stair and summit at f300, and trace hierarchy and horizon at f450. Hold full-sequence rendering until the anchor review.

### CPU smoke test

Blender 5.3.0 rendered f060 at 640×360 and 8 samples in 1.66 s on Cycles CPU with OpenImageDenoise and the final compositor. This environment exposed neither a Metal device nor ModernGL, so the smoke test used the CPU compositor and NumPy sky. The rendered trio shows the white inputs and the black output at the start of its delayed flip. The Blender preflight counted 16,407 body/flag pairs at f180 and 21,811 at f300. At f450 the shared ground atlas carries the view. The circuit tests passed. FFprobe verified the score as 20.000 seconds of 48 kHz stereo PCM.

### Metal handoff

Run from the AILab root. The strict `--device METAL` option verifies GPU availability before building the scene. The default `--device auto` switches to CPU when Metal is unavailable. Each run writes per-frame render timings and camera matrices to `render_metrics.json`.

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 60,180,300,450 --samples 32 --res 1280x720 --device METAL \
  --out-dir human_computer/renders/anchors/v1

python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  human_computer/renders/anchors/v1/f060.png \
  human_computer/renders/anchors/v1/f180.png \
  human_computer/renders/anchors/v1/f300.png \
  human_computer/renders/anchors/v1/f450.png \
  --out human_computer/renders/anchors/v1_sheet.png \
  --columns 2 --labels 'f060 AND gate' 'f180 Data Bus Avenue' \
  'f300 Command Pyramid' 'f450 Living motherboard' --frame-tag 'The Human Computer / V1'
```

## V3 · Drama-reference rebuild

The low opening moves along stone bleachers with paired lanterns and imported Qin armor. The raised causeways cross nine excavated courts, and the pyramid carries 13,048 stations over 35 treads on each of four faces. The arena adds 18,900 stations. Horse.glb couriers use the original morph animation. Imported Han gate, tower, chariot, pavilion and cauldron geometry uses local texture atlases. Poly Haven sand and the graded Industrial Sunset HDRI supply the basin surfaces and sky.

The 48-second camera timeline and lantern swells follow the editorial cue times. The stereo, 48 kHz PCM score contains exactly the first 48.000 seconds of the supplied Epiphany recording. The scene starts the score at f000 and fades the picture from f1116 through f1151. Cycles persistent data is enabled.

The circuit test passed across the extended timeline. Blender 5.3 preflight imported 11 DAE files and Horse.glb with nonempty meshes and UVs, validated the 1.78 m soldier, checked camera clearance at each anchor and sampled the entire path at half-frame steps. The f120 smoke image was rendered at 480×270 with four CPU samples in 2.48 s and decoded successfully. The local run used the NumPy solar layer with the supplied HDRI. Full-resolution frames and the breakdown await the Apple M5 Metal pass.

### Gemini handoff

Run from the AILab root. This renders only the four anchors and two f420 diagnostics.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
renderer=human_computer/scenes/build_and_render.py
anchors=human_computer/renders/anchors
sheet=.agents/skills/code-scifi-short/scripts/anchor_sheet.py

"$blender_bin" --background --python-exit-code 1 --python "$renderer" -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 32 --device METAL --out-dir "$anchors/v3"

"$blender_bin" --background --python-exit-code 1 --python "$renderer" -- \
  --frames 420 --res 1280x720 --samples 16 --mode wireframe --device METAL --out-dir "$anchors/v3_diag"

"$blender_bin" --background --python-exit-code 1 --python "$renderer" -- \
  --frames 420 --res 1280x720 --samples 16 --mode clay --device METAL --out-dir "$anchors/v3_diag"

python3 "$sheet" "$anchors/v3/f120.png" "$anchors/v3/f420.png" "$anchors/v3/f720.png" \
  "$anchors/v3/f1020.png" --out "$anchors/v3_sheet.png" --columns 2 \
  --labels 'f120 Display Array' 'f420 Causeways' 'f720 CPU Pyramid' 'f1020 Motherboard'

python3 "$sheet" "$anchors/v3_diag/f420_wireframe.png" "$anchors/v3_diag/f420_clay.png" \
  "$anchors/v3/f420.png" --out "$anchors/breakdown_sheet.png" --columns 3 \
  --labels Wireframe Clay Final --frame-tag 'The Human Computer / V3 / f420'
```

For the eventual sequence assembly, use `audio/epiphany_48s.wav` as the 48-second master cue and image frame zero as its matching start. Keep `audio/final.wav` as the earlier procedural score.

## V4 · Physical flags and stone basin

The Display Array now uses woven ink-black and ivory flags. The white fabric mixes 28% translucent shading with a roughly 0.82 surface roughness. Circuit states drive each staff through the grip, with animated cloth ripple and small station-to-station timing offsets. The opening keeps the white input pair and the black delayed output. Cauldrons, braziers, causeway lamps and courier torches carry the warm firelight.

The clock expands in radial bands from the pyramid and sweeps down the courts from the buses. Reflected flag and soldier marks replace the emissive map at distance. The loess paths remain matte and the slate treads carry directional relief. The basin has 24 new imported watchtowers for 36 total, linked ramparts, Han gateways, raised stone approaches and tapered pylons. The 35-tier pyramid still holds 13,048 stations. A moving cloud stencil filters direct sunlight over the entire set. Depth dust replaces the sampled fog boxes, and the sky is smoothed around the solar highlights.

The circuit test passed. Blender 5.3 preflight verified all 11 Collada assets and Horse.glb, the physical hero-flag framing and camera clearance at the four anchors, and the lack of emission on the flag, ground, pit and tread surfaces. f120 was visually reviewed as a 480×270, four-sample CPU smoke render at 0.94 s. The 48-second cue, anchor frames, shot path and Cycles persistent data remain in use. The wide-frame visual review awaits the Metal anchors.

### Gemini handoff

Run from the AILab root. The command renders the four V4 anchors, then assembles the 2×2 sheet.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
anchors=human_computer/renders/anchors

"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 32 --device METAL --out-dir "$anchors/v4" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v4/f120.png" "$anchors/v4/f420.png" "$anchors/v4/f720.png" "$anchors/v4/f1020.png" \
  --out "$anchors/v4_sheet.png" --columns 2 --frame-tag 'The Human Computer / V4' \
  --labels 'f120 Linen on the terraces' 'f420 Sunken courts' 'f720 CPU Pyramid' 'f1020 Basin'
```

## V4.1 · Bronze horizon and axial wide shot

The depth compositor now applies one exponential aerial haze to ground and mountains. It starts at 350 m, has a 5,200 m scale and caps at 48%. Sky pixels stay outside that composite. Buried foothill skirts and an eastern ridge return overlap the 40 km basin. The wide-shot sky grades from smoky sepia into a warm orange horizon. The grade and extra sunlight ease in after f340, preserving the f120 camera, flag materials and lighting.

At f1020 the 29 mm camera sits at (−138, −680, 340) and looks through the central axis toward (0, 950, 20). All nine courts and the pyramid crest remain in view. The lighter ivory reflectance applies to distant cloth detail. The central spine and cross-axes use dark slate paving and small physical amber lamps.

Circuit tests and Blender preflight passed, including clearance at all four anchors and the f120 flag framing. A separate geometry check traced 81 azimuths at each of f420, f720 and f1020. The mountain ridges concealed the basin edge in every sample. The f1020 CPU smoke frame rendered at 480×270 and four samples in 0.87 s. Visual review of the smoke frame found no foreground fog blob or horizon stripe. The full-resolution f420 and f720 continuity checks remain part of Gemini's anchor review.

### Gemini handoff

Run from the AILab root. This renders only the four V4.1 anchors.

```sh
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 32 --device METAL \
  --out-dir human_computer/renders/anchors/v4_1
```

## V5 · Eroded basin and drifting dust

Three concentric ranges now surround the basin. Their 390,400 quads combine ridged fractal noise with downhill drainage carving, and the rock shader combines the Poly Haven sand albedo with slope-dependent strata and bump. All range skirts reach z = −225 m. At f420, f720 and f1020 the new ranges hid the basin edge in all 81 sampled horizon directions per shot.

The nine sunken courts have six stepped courses, slate nosings, braced timber galleries and perimeter standards. The shared rank shader adds small reflective bronze shoulder highlights and stronger ivory-and-ink separation on distant formations. The physical flags, camera path and f120 key and fill are unchanged.

The basin veil and horizon curtain are two animated Principled Volume domains with 0.65 anisotropy and smooth zero-density boundaries. Both clear a 25 m radius around the hero gate. V5 uses the rendered dust for aerial perspective. Removing the old screen-space bronze tint eliminated mottling where camera samples scattered before reaching the terrain. Cycles uses a 2.5 volume step rate, a 48-step cap, zero volume bounces and OpenImageDenoise.

Circuit tests and Blender preflight passed for the assets and all four camera poses. The final f1020 smoke image rendered at 480×270 and four CPU samples in 9.93 s. It shows the dust crossing the towers and foothills while the central structure stays visible. Full-resolution appearance and Metal render times remain to be checked.

### Gemini handoff

Run from the AILab root. This renders only the V5 anchor frames.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
anchors=human_computer/renders/anchors

"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 32 --device METAL --out-dir "$anchors/v5" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v5/f120.png" "$anchors/v5/f420.png" "$anchors/v5/f720.png" "$anchors/v5/f1020.png" \
  --out "$anchors/v5_sheet.png" --columns 2 --frame-tag 'The Human Computer / V5' \
  --labels 'f120 Linen on the terraces' 'f420 Signal galleries' 'f720 CPU Pyramid' 'f1020 Dust over the basin'
```

## V5.1 · Umber basin floor

Wide-view soil uses 0.37× red, 0.35× green and 0.32× blue of the V5 albedo. The umber tint eases in from 95 to 380 m of view distance and sits beneath the slate paths, ivory flags, ink shadows and bronze flecks. Cycles uses a 4.0 volume step rate and a 36-step cap.

The f1020 CPU smoke check rendered at 480×270 and four samples in 9.16 s. The basin reads as dark earth beside the foothills, without the cream rectangle in this preview. Final Metal confirmation and timing remain for review.

### Gemini handoff

```sh
anchors=human_computer/renders/anchors
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 32 --device METAL --out-dir "$anchors/v5_1" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v5_1/f120.png" "$anchors/v5_1/f420.png" "$anchors/v5_1/f720.png" "$anchors/v5_1/f1020.png" \
  --out "$anchors/v5_1_sheet.png" --columns 2 --frame-tag 'The Human Computer / V5.1'
```

## V6 · Dense outer-basin floorplan

The new 1024×1024 RGBA atlas covers a 9.216 km square. Mirrored SRAM and register banks alternate with ALU clusters and three- to five-lane Manhattan trunks. The trunks meet at widened junctions and connect to the existing central spine. The layout places occupied bays on 91.8% of the die. At 1.6 m pitch, the weighted coverage represents roughly 29.5 million procedural rank positions. The close and mid-distance physical soldier instances continue to use the existing stage layout.

The atlas channels carry flag state, trench relief or bus packets, zone class, and rank coverage. The shader uses those data for recessed bays, directional soldier shadows, ivory and ink cloth flecks, bronze highlights, and tiny reflected amber marks on the bus dividers. The new floorplan fades in after f420. Both early anchors retain the V5.3 stage atlas. The 390,400 mountain quads, 36 towers, cameras, galleries, flags and both dust bases at z = −5 m are preserved.

The circuit test passed in 0.46 s. Blender preflight passed at all four anchors. The 1024² NumPy update plus Blender image upload took a median of 2.76 ms and a 95th-percentile time of 3.35 ms over 52 updates. That measurement covers the new floorplan buffer and CPU-side upload. The single f720 smoke render ran at 480×270 and four CPU samples in 4.12 s. The full-resolution wide shots remain for Metal review.

### Gemini handoff

Run from the AILab root. This renders the two wide V6 anchors and creates the comparison sheet.

```sh
anchors=human_computer/renders/anchors
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 720,1020 --res 1280x720 --samples 32 --device METAL --out-dir "$anchors/v6" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v6/f720.png" "$anchors/v6/f1020.png" --out "$anchors/v6_sheet.png" --columns 2 \
  --frame-tag 'The Human Computer / V6' --labels 'f720 CPU Pyramid' 'f1020 Basin floorplan'
```

## V7 · Cool shadows, molten sunlight and anamorphic optics

The camera sky grades from steel indigo into a molten-gold horizon. An independent cool HDRI fill reaches the courts, shaded mountain gullies and pyramid faces, while the low gold key lights the flag cloth and the crimson-amber fires pick out the summit and causeways.

Three drifting gaps in the shadow stencil let the key light scatter through the two existing dust domains. One opening crosses the pyramid while the others cross the outer arrays and watchtowers. Both domains still start at z = −5 m with shadow visibility disabled. Cycles retains the 4.0 volume step rate and 36-step cap. The V6 floorplan, geometry, camera path and flags carry forward.

The compositor uses two horizontal streaks at threshold 2.2 and strength 0.22, fog glow at threshold 1.7 and strength 0.18, and a fitted radial lens with −0.008 distortion and 0.0025 dispersion. A soft highlight shoulder comes after glare and the animated 35 mm grain uses a repeatable seed per frame. AgX Medium High Contrast retains shading detail in the courts.

The circuit test and Blender 5.3 preflight passed, including camera clearance at all four anchors, compositor wiring and grain animation. The f1020 smoke render took 3.69 s at 480×270 and four CPU samples. It shows golden shafts crossing cool basin shadows. The linear RGB buffer was finite and the display PNG used levels 2–253 with no clipped channels. Full-resolution Metal review is pending.

### Gemini handoff

Run from the AILab root to render the four P4 anchors and build the V7 contact sheet.

```sh
anchors=human_computer/renders/anchors
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 24 --device METAL --out-dir "$anchors/v7" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v7/f120.png" "$anchors/v7/f420.png" "$anchors/v7/f720.png" "$anchors/v7/f1020.png" \
  --out "$anchors/v7_sheet.png" --columns 2 --frame-tag 'The Human Computer / V7' \
  --labels 'f120 Display Array' 'f420 Signal galleries' 'f720 CPU Pyramid' 'f1020 Basin vista'
```

## V8 · Instanced stone chip basin

The 1024×1024 atlas places 60,258 stone units across the 600–3,800 m ring. The placement mask reserves the camera corridor, the central precinct and the footprints of the existing ramparts, roadways and towers. Cache terraces rise 2.0–4.5 m and carry the same world-addressed flag signal as the ground. ALU walls enclose the logic courts, with turret crowns reaching up to 6 m. Slate viaducts rise 3.25 m along the Manhattan lanes, and 12–28 m pylons frame the junctions.

| Unit | Instances | Triangles per prototype |
| --- | ---: | ---: |
| Cache plinth | 28,369 | 36 |
| ALU retaining wall | 19,824 | 28 |
| ALU corner turret | 9,912 | 28 |
| Bus viaduct | 1,859 | 44 |
| Junction landing | 42 | 20 |
| Signal pylon | 210 | 28 |
| Signal beacon with amber cap | 42 | 40 |
| **Total** | **60,258** | |

One Geometry Nodes graph shares these seven meshes across the point placements. It outputs instances directly, and Cycles keeps persistent data enabled. The relief rises during the existing VLSI transition after f420 through f623. The early anchors use the V7 stage, and the wide shots carry forward the V7 lighting, 390,400 mountain quads and two dust domains at z = −5 m.

Circuit tests and Blender 5.3 preflight passed. Blender evaluated zero die instances at f120 and f420 and 60,258 at f720 and f1020. All four camera positions cleared nearby geometry. Ray checks hit the raised cache decks, and the f1020 comparison shows relief shadows breaking up the foreground bays. The 480×270 four-sample CPU smoke render took 6.84 s. Full-resolution Metal timing against the 14 s target is pending.

### Gemini handoff

Run from the AILab root to render the two wide anchors and the f420 regression check, then build the V8 sheet.

```sh
anchors=human_computer/renders/anchors
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 420,720,1020 --res 1280x720 --samples 24 --device METAL --out-dir "$anchors/v8" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v8/f420.png" "$anchors/v8/f720.png" "$anchors/v8/f1020.png" \
  --out "$anchors/v8_sheet.png" --columns 3 --frame-tag 'The Human Computer / V8' \
  --labels 'f420 Signal galleries' 'f720 CPU Pyramid' 'f1020 Stone chip basin'
```

## V9 · Display Array close-up

The three logic-gate soldiers and six nearby front-rank soldiers now use smooth, level-one subdivision on their 0 A.D. bodies and helmets. Layered lacquered pauldrons, bronze-edged lamellae, recessed helmet peaks and planted bronze ge halberds give the close silhouettes more definition. A warm raking light picks out the bronze while the eyes sit under the helmet brows.

Each of the nine flags has 640 connected quads in a 32×20 grid. Three traveling wind waves billow the free edge with the hoist pinned. The hems carry visible stitches, hemp lashings secure the cloth, and the shafts have bronze finials. The linen adds two scales of weave and dirt at the lower hem. Ivory uses 30% translucent shading, and the flag color still comes from the circuit clock.

Seven near terrace rows have staggered sandstone blocks, chipped bevels, recessed mortar and Poly Haven surface grain. The foreground parapet supports the Han bronze cauldron with an ash bed, individual hot coals, flame tips and a flickering point light.

The circuit test and Blender 5.3 preflight passed at all four anchors. Preflight counted 5,760 cloth quads, 36,612 subdivided body and helmet faces, and 84,672 fitting and halberd triangles across the nine soldiers. The checks also confirmed the pinned hoists, f120 cauldron framing, the 60,258 stone instances at both wide anchors, the 390,400 mountain quads and both dust domains. The f120 smoke PNG took 5.09 s at 480×270 and four CPU samples. The close-up and f420 regression check are ready for full-resolution Metal review.

### Gemini handoff

Run from the AILab root to render the close-up and gallery anchors, then build the V9 contact sheet.

```sh
anchors=human_computer/renders/anchors
/Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
  --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420 --res 1280x720 --samples 24 --device METAL --out-dir "$anchors/v9" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v9/f120.png" "$anchors/v9/f420.png" \
  --out "$anchors/v9_sheet.png" --columns 2 --frame-tag 'The Human Computer / V9' \
  --labels 'f120 Display Array close-up' 'f420 Signal galleries'
```

## V10 · Close passes, shutter motion and airborne effects

The camera skims the Display brazier and the added ivory standard, dips below the timber cross-causeway before climbing alongside a courier, and brushes past the southwest signal tower roof before opening back onto the pyramid. All four anchor poses and lenses carry forward. The wind adds up to 0.078° of rotation between anchors, and a short focus pull follows the first brazier as it crosses the foreground.

Cycles uses a centered 0.45-frame shutter. The frame handler evaluates the camera, cloth, horse and rider motion, fire, and airborne particles at fractional times. The circuit atlas and crowd visibility are sampled once per output frame so the geometry keeps stable instance IDs during exposure. The nine hero soldiers breathe and sway at staggered phases.

The airborne layer shares two instanced meshes across 2,390 dust grains and 904 embers. Ember sources include the Display cauldron, tower brazier, summit cauldrons and causeway torches. Four soft translucent puffs per courier follow the routes in world space. The puff surfaces avoid the acceleration-structure cost of forty small moving volumes while supporting shutter motion. The two V7 dust domains continue to provide the basin-scale scattering.

Circuit and Blender 5.3 preflight checks passed. The clearance sweep covered 9,211 camera positions over the entire timeline, including shutter overhang. Nearest measured clearances were 1.64 m at the Display cauldron, 2.19 m at the ivory standard in its f120 pose, 1.67 m at the bridge and 4.80 m at the tower roof. The wide anchors still evaluated 60,258 die instances. The f120 CPU smoke PNG took 5.87 s at 480×270 and four samples. A linear EXR check found finite pixels, and the actual render evaluated f119.775, f120 and f120.225 with distinct camera, cloth, horse and ember states. Full-resolution Metal review and timing against the 16 s target are pending.

### Gemini handoff

Render the four anchor frames and assemble the contact sheet from the AILab root.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
anchors=human_computer/renders/anchors
"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 24 --device METAL --out-dir "$anchors/v10" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v10/f120.png" "$anchors/v10/f420.png" "$anchors/v10/f720.png" "$anchors/v10/f1020.png" \
  --out "$anchors/v10_sheet.png" --columns 2 --frame-tag 'The Human Computer / V10' \
  --labels 'f120 Display embers' 'f420 Signal galleries' 'f720 CPU Pyramid' 'f1020 Basin vista'
```

After anchor review, render f420–f563 for the six-second benchmark. The selection follows the gallery reveal through the pier and courier pass, with the matching six seconds of score.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
benchmark=human_computer/renders/v10_benchmark
"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --start 420 --end 563 --res 1280x720 --samples 24 --device METAL --out-dir "$benchmark/frames" && \
ffmpeg -framerate 24 -start_number 420 -i "$benchmark/frames/f%03d.png" \
  -ss 17.5 -i human_computer/audio/epiphany_48s.wav -frames:v 144 -t 6 \
  -vf 'scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p' \
  -c:v libx264 -crf 18 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
  -c:a aac -b:a 192k -movflags +faststart "$benchmark/v10_benchmark.mp4" && \
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames,duration -of compact "$benchmark/v10_benchmark.mp4"
```

## V11 · Orbital computation, cavalry packets and the Chaotic Era

The 1024² floorplan and nine court tiles decode a 16-bit three-body kick/drift register trace. Fetch and result packets serialize real instruction bits on the spine and turn into branch lanes. Cache banks strobe selected word lines at different phases, while rectangular ALU blocks expose XOR, AND, staged carry outputs and the latched sum. Court soldiers and their distant flag shader sample the same decoded states. The chip retains 60,258 architectural instances.

Fifty couriers ride in twenty two- and three-horse formations, including ten chariots. Traffic runs both directions on the central road and both cross-bridges, and cross-traffic enters the spine intersection between packets. Six gallop phases share six horse meshes. The chariots share a single mesh, and each courier has a torch and four translucent hoof-dust puffs.

The three eroded mountain ranges carry slope-dependent frost and snow, with fourteen Great Wall beacons and crenellated ramparts on the inner crest. The CPU bridges and towers gain timber bracing, stone parapets and hanging crimson banners. The 48-second weather arc moves from frost-blue twilight through the ochre gale and storm break to triple-sun dawn. Dust advects at three times its V10.1 rate. V10.1 supplies the nine camera waypoints, and both V10.2 firefly clamps apply through the weather transitions.

Circuit tests and Blender 5.3 preflight passed at all four anchors. The clearance sweep checked 9,211 camera positions with a minimum measured solid clearance of 1.41 m. Blender verified all 50 couriers, 14 wall beacons, 60,258 VLSI instances at the wide anchors, 390,400 mountain quads and both z = −5 m dust domains. The f1020 CPU smoke render took 5.99 s at 480×270 and four samples, with finite linear color. Full-resolution Metal review is pending.

### Gemini handoff

Run from the AILab root for the 1280×720 anchor review.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
anchors=human_computer/renders/anchors
"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 24 --device METAL --out-dir "$anchors/v11" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v11/f120.png" "$anchors/v11/f420.png" "$anchors/v11/f720.png" "$anchors/v11/f1020.png" \
  --out "$anchors/v11_sheet.png" --columns 2 --frame-tag 'The Human Computer / V11' \
  --labels 'f120 Winter twilight' 'f420 Sandstorm gale' 'f720 Storm break' 'f1020 Triple-sun dawn'
```

After anchor review, use 960×540 at 16 samples for the 48-second timing preview. The AAC track starts with the first frame of the Epiphany excerpt.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
preview=human_computer/renders/v11_preview
"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --start 0 --end 1151 --res 960x540 --samples 16 --device METAL --out-dir "$preview/frames" && \
ffmpeg -framerate 24 -start_number 0 -i "$preview/frames/f%03d.png" \
  -i human_computer/audio/epiphany_48s.wav -map 0:v:0 -map 1:a:0 -frames:v 1152 -t 48 \
  -vf 'scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p' \
  -c:v libx264 -crf 18 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
  -c:a aac -b:a 192k -movflags +faststart "$preview/v11_preview.mp4" && \
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration -of compact "$preview/v11_preview.mp4"
```

## V11.1 · Two-handed signals and 三日凌空

Each of the nine close soldiers holds ivory linen in the right hand and ink linen in the left. Both flags use the 32×20 wind mesh. The circuit raises the signal hand and lowers the other while the shoulders, grips and staffs move together at shutter subframes. The tips cross in projection during a turnover, with the shafts separated in depth. The 48,849 regiment stations use independently articulated left and right sleeves and two fixed-material flag prototypes. The station visibility test runs before the hand offsets, so both flags appear together wherever the modeled regiment is visible.

The camera sky uses 8.55°, 6.05° and 4.35° solar radii. Charcoal twilight and the ochre gale give way to molten granulation, scarlet limbs and cloud bands over the discs. One continuous azimuth sweep carries the three discs between the storm and apocalypse compositions. The narrow f720 view sees cropped solar limbs. At f1020 the primary aligns with the CPU spine. The V10.2 direct clamp of 10 and 0–10 RGB clamp ahead of glare both apply.

Blender 5.3 preflight passed all four anchors. It verified 18 fixed hero flag materials, 640 cloth quads per flag, and opposite staff-tip travel through the AND-gate transition. At 81 sampled poses the staggered staff centerlines kept at least 0.09 m separation. Evaluated left/right instance counts matched at each anchor. The f1020 aerial uses the existing distant rank shader beyond the geometry LOD. The f120 CPU smoke PNG decoded at 480×270 and four samples in 15.87 s. The f720 and f1020 sky compositions were checked with projected sky plates. Full-resolution Metal review is pending.

### Gemini handoff

Run from the AILab root for the 1280×720 anchor review.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
anchors=human_computer/renders/anchors
"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --frames 120,420,720,1020 --res 1280x720 --samples 24 --device METAL --out-dir "$anchors/v11_1" && \
python3 .agents/skills/code-scifi-short/scripts/anchor_sheet.py \
  "$anchors/v11_1/f120.png" "$anchors/v11_1/f420.png" "$anchors/v11_1/f720.png" "$anchors/v11_1/f1020.png" \
  --out "$anchors/v11_1_sheet.png" --columns 2 --frame-tag 'The Human Computer / V11.1' \
  --labels 'f120 Two-handed signals' 'f420 Sandstorm gale' 'f720 Crimson storm break' 'f1020 Triple suns'
```

Render the 48-second preview at 960×540 and 16 samples, then mux the matching Epiphany excerpt.

```sh
blender_bin=/Applications/Blender.app/Contents/MacOS/Blender
preview=human_computer/renders/v11_1_preview
"$blender_bin" --background --python-exit-code 1 --python human_computer/scenes/build_and_render.py -- \
  --start 0 --end 1151 --res 960x540 --samples 16 --device METAL --out-dir "$preview/frames" && \
ffmpeg -framerate 24 -start_number 0 -i "$preview/frames/f%03d.png" \
  -i human_computer/audio/epiphany_48s.wav -map 0:v:0 -map 1:a:0 -frames:v 1152 -t 48 \
  -vf 'scale=out_color_matrix=bt709:in_range=full:out_range=tv,format=yuv420p' \
  -c:v libx264 -crf 18 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv \
  -c:a aac -b:a 192k -movflags +faststart "$preview/v11_1_preview.mp4" && \
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,duration -of compact "$preview/v11_1_preview.mp4"
```
