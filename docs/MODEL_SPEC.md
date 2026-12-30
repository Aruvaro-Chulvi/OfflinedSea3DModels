# Model specification

*[Leer en español](MODEL_SPEC.es.md)*

Every model in this repository follows the same rules, so that any of them can be dropped on the seabed in
[Offlined](https://www.offlined.org) (Wiki Submarine, Seas and Oceans) — or in any other program — at the right
place, size and heading, without manual tweaks.

## 1. Where a model goes

```
models/
  item/<Wikidata id>/      one particular wreck or site            e.g. models/item/Q25173/  (RMS Titanic)
  class/<Wikidata id>/     every ship of a vessel class            e.g. models/class/Q10374571/ (Type VIIC U-boat)
  vehicle/<Wikidata id>/   every aircraft of a type                e.g. models/vehicle/Q6478/   (Airbus A330)
```

The Wikidata id (`Q…`) identifies the thing without depending on any language. You can look it up on
[wikidata.org](https://www.wikidata.org) or in [`catalog/catalog.json`](../catalog/catalog.json).

Offlined picks, for each wreck in the catalog, the first that exists:
`item/<its id>` → `class/<its vessel class>` → `vehicle/<its aircraft type>` → a **generic model** drawn by
code for its family (liner, warship, submarine, cargo ship, sailing ship, aircraft…).

Each folder holds:

| File | Required | What |
|---|---|---|
| `model.glb` | yes | The model **as it lies on the seabed today** (broken, rusted, half buried…). |
| `meta.json` | yes | Who made it, licence, sources, position and heading. See §4. |
| `preview.jpg` | recommended | A picture of the model, 1280 × 720, for the catalog page. |
| `model_built.glb` | optional | The ship or aircraft **as it was when it sailed or flew**, for a before/after view. |

## 2. Format

- **glTF 2.0 binary** (`.glb`), one file with everything inside (no external `.bin` or textures).
- Extensions allowed: `KHR_mesh_quantization`, `KHR_texture_transform`, `EXT_mesh_gpu_instancing`,
  `KHR_materials_emissive_strength`, `EXT_texture_webp`. **Not allowed in the repository:** Draco, meshopt and
  KTX2/Basis compression (contributed models stay plain and easy to open). Every release also carries each model
  gzipped (`.glb.gz`, "gz" in the manifest) and, made by `tools/build_release.py` with `tools/meshopt/compress.mjs`,
  a meshopt copy (`.mo.glb.gz`, "mo": `EXT_meshopt_compression` over the same quantized data, lossless, about a third
  smaller). Offlined 4.x downloads "mo"; older Offlined keeps downloading "gz".
- **Make it light**: 16-bit positions and texture coordinates and 8-bit normals (`KHR_mesh_quantization`), and
  **instancing** (`EXT_mesh_gpu_instancing`) for anything repeated — rusticles, anemones, plates, rivets…: the shape
  is stored once, plus where each copy goes. [`tools/scenekit.py`](../tools/scenekit.py) `write_model()` does both.
- Textures: JPEG, PNG or WebP, **2048 × 2048 px at most**, power-of-two sizes preferred. The models in this
  repository carry WebP (`EXT_texture_webp`, required) of **1024 px at most**: at the distances Offlined shows a
  wreck the difference with 2048 px cannot be seen, and the model loads faster. [`tools/slim.py`](../tools/slim.py)
  does it (and drops unused materials, joins blocks and instanced copies that can be joined); `write_model()` runs it
  by itself.
- Materials: PBR metallic-roughness (the glTF default). No lights, cameras or animations.

## 3. Scale, axes and origin

- **Real size, in metres** (1 glTF unit = 1 m). The Titanic is 269 m long, not 2.69 m.
- **+Y is up.** **The bow (front) points to +Z** — the glTF convention for "forward". Starboard is −X.
- **Origin = where the wreck touches the seabed**, under the middle of the hull (or of the main piece).
  `y = 0` is the seabed line: what is buried goes below 0. Do not model the seabed itself — Offlined draws
  it from the GEBCO data; a little sediment heaped against the hull is fine.
- Several pieces (the Titanic's bow and stern, 600 m apart; a debris field) go in the same file, each at its
  real place relative to the origin, within 1 km.

## 4. `meta.json`

```json
{
  "id": "Q25173",
  "kind": "item",
  "name": "RMS Titanic",
  "state": "broken",
  "heading": 33,
  "position": { "lat": 41.7325, "lon": -49.9469, "source": "https://…" },
  "depth": -3800,
  "authors": [{ "name": "Your Name", "url": "https://github.com/you" }],
  "license": "CC-BY-4.0",
  "sources": [{ "title": "Wreck survey 2010 (plan of the debris field)", "url": "https://…" }],
  "triangles": 148000,
  "notes": "Bow section only detailed; stern simplified."
}
```

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | The Wikidata id, the same as the folder name. |
| `kind` | yes | `item`, `class` or `vehicle` — the same as the parent folder. |
| `name` | yes | Name in English (as in the catalog). |
| `state` | yes (item) | `intact`, `broken` (in pieces), `scattered` (debris field), `capsized` (upside down) or `buried`. |
| `heading` | yes (item) | Where the **bow** points, in degrees clockwise from north (0–359). |
| `position` | no | Only if the wreck site differs from the catalog's: `lat`, `lon` and a `source`. |
| `depth` | no | Real depth of the wreck in metres (negative), if known better than GEBCO's ~1 km grid. |
| `pieces` | no | For a wreck broken into pieces lying far apart (more than 1 km, or at different depths): `{ "node name": { lat, lon, heading, depth, source } }`. Each of those nodes is modelled around its own origin (in the file it can sit at its offset from the main piece, with +Z north and +X west); programs that know the seabed place it on its own spot. |
| `hole` | no | For a place that is a hole in the seabed (a blue hole, a crater): `{ "r": radius in m, "floor": depth of its floor below the origin in m (negative) }`, centred on the origin. The model gives the walls, the floor and a lid of seabed round the opening (the origin sits at the level of the surrounding bottom); programs that draw the seabed open it down to the floor inside r so you can go down into it. |
| `authors` | yes | Everyone who made it. `url` is optional. |
| `license` | yes | `CC-BY-4.0` or `CC0-1.0`. Nothing else is accepted (see [NOTICE](../NOTICE.md)). |
| `sources` | yes | The plans, photos, surveys or papers you used. At least one. |
| `based_on` | no | If the model adapts someone else's work: `{ "title", "author", "url", "license" }` — that licence must be CC-BY-4.0 or CC0-1.0 too. |
| `triangles` | no | Filled in by the checker if missing. |
| `notes` | no | Anything worth knowing. |

## 5. Size limits

| | `item` | `class` / `vehicle` |
|---|---|---|
| File size | 8 MB | 5 MB |
| Triangles | 200,000 | 120,000 |

The checker in [`tools/validate.py`](../tools/validate.py) runs on every pull request and tells you what is
wrong. You can run it yourself: `python tools/validate.py`.

## 5b. Nothing floats, nothing stands off its surface

Every piece of a model must touch something: the hull it belongs to, another piece, or the seabed. A wreck's
loose plates, a funnel that fell, a propeller torn off lie **on** the bottom or on the wreck, never a few
centimetres over it. Painted markings, windows, portholes and letters lie **on** their surface (a few millimetres
out, so they do not flicker), following its curve: a flat disc on a curved wing or fuselage is not allowed.

[`tools/geomcheck.py`](../tools/geomcheck.py) checks both (it needs numpy: `pip install numpy`) and runs on every
pull request. It fails a model with a piece more than 5 cm from everything (not on the seabed), or a decal more than
2 cm off its surface. If something really hangs free (a cable to the surface…), add it to
`tools/geomcheck_allow.json` with the reason. [`tools/seat.py`](../tools/seat.py) (`python tools/seat.py Q…`) moves
what was left a few centimetres off onto what it nearly touches, in the model already written.

Models built by code here get this for free: [`tools/fixkit.py`](../tools/fixkit.py) runs inside
`scenekit.write_model()` and lays decals on their surfaces and settles loose pieces on what is under them.

## 6. Going inside

In Offlined you can swim into a wreck. If the real one is open — a hatch without its cover, a hull torn in two, a hangar —
its model can be too:

- Give the hull its thickness and an inner side; do not leave a black hole or a wall painted like an opening.
- Openings wide enough for a diver (about 0.7 m) and a way through: hatch, hold, passage. Say in the pull request where one
  goes in.
- Model what is known to be inside, and only as much as can be seen from the way. An invented layout is said in `notes`.
- Do not open what is closed in the real wreck, and leave closed the war graves that must not be entered.

## 7. Names of the nodes

Offlined recognises some parts by the name of their top node:

| Name | What Offlined does with it |
|---|---|
| `sediment`, `sediment_…` | Sand or mud against the wreck: takes the colour of the seabed there. |
| `stones`, `debris_field` | Lies around the wreck: does not count for its size or for the camera. |
| `bow_section`, `mid_section`, `stern_section`, `fore_section`, `aft_section`, `nose_section`, `tail_section` | Big separate pieces: each gets its own "Go to" button. |
| `hull`, `main` | The main piece. |
| `interior…`, `cargo_…` | What is inside: drawn only when the camera is near. |
| `fittings_…`, `loose_…`, `rusticles` | Repeated things, as instances. |

Any other name is allowed.

## 8. What is not exact

People will take the model for the truth, so say what is not:

- **Position** not published, or only roughly: `position` with the best known point, its `source`, and in `notes` that it is
  approximate. If it is kept secret (looting, graves), **do not publish it**: give a wide approximate point.
- **Heading, present state, colours, interior** you could not confirm: in `notes`, one short sentence each.
- If nothing is known of how the wreck looks today, say it, and model it with restraint.

## 9. Good practice

- Model what can be **seen today**: the wreck, not the ship. If you also want the ship as built, add
  `model_built.glb`.
- Use real plans and survey data, and cite them.
- Make it worth a close look: in Offlined you can come within a couple of metres of any part of the wreck. Rust,
  rusticles and recognisable objects in the debris field make a wreck interesting.
- **No marine life**: no fish, corals, anemones or weed. Offlined adds what lives in each sea and at each depth, and takes
  away what a model brings. Only places that *are* life (a coral reef, a vent field) carry their own.
- Many wrecks are graves: never human remains. Leave out Nazi emblems, also on the ship as built.
- Do **not** copy models from other websites unless their licence is CC-BY-4.0 or CC0-1.0 and you name the
  author in `based_on`. Many sites (Sketchfab included) host models under *NonCommercial* or custom licences:
  those cannot come here.
