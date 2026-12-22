# GNM Head internal anatomy (optional add-on)

`gnm.shape.anatomy` turns a GNM Head v4 identity and expression into closed,
labelled tissue volumes, a voxel grid, and closed surface meshes. Existing GNM
code does not depend on it and is unchanged.

> [!WARNING]
> GNM Head is a surface model. Everything below the skin, apart from the teeth,
> tongue, mouth lining and eyes that GNM already has, is a **procedural
> approximation**. It is not segmented from medical images, not fitted to any
> person, and not suitable for medical use.

![Sagittal slices](assets/readme/anatomy_sagittal.png)
![Coronal slices](assets/readme/anatomy_coronal.png)
![Axial slices](assets/readme/anatomy_axial.png)

## Commands

The model is downloaded on first use. Add `--model_path=gnm_head.npz` to use a
local file.

```bash
# Neutral head at 1 mm.
python -m gnm.shape.anatomy.make_voxels --output=neutral.npz --spacing_mm=1

# Controlled pairs at 1 mm: voxels, outer skin, tissue meshes and reports.
python -m gnm.shape.anatomy.make_pairs --output_dir=pairs --spacing_mm=1

# The same pairs at 2 % of their full size, meshes only.
python -m gnm.shape.anatomy.make_pairs --output_dir=small --scale=0.02 --novoxels

# Without the correction of the resting tongue, for comparison.
python -m gnm.shape.anatomy.make_voxels --output=plain.npz --nocorrect_tongue

# Time sequences.
python -m gnm.shape.anatomy.make_sequence --preset=swallow --output_dir=swallow
python -m gnm.shape.anatomy.make_sequence --curves=curves.json --output_dir=out
```

`--crop_mm=xmin,ymin,zmin,xmax,ymax,zmax` limits `make_voxels` to a box. A crop
holds exactly the labels that the full grid has there. `--identity_seed` samples
an identity, and `--parameters` reads `identity` and `expression` from a file.

```python
from gnm.shape import gnm_numpy
from gnm.shape.anatomy import controlled_pairs, head_anatomy

gnm = gnm_numpy.GNM.from_remote(
    gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD)
anatomy = head_anatomy.HeadAnatomy(gnm)
expression = controlled_pairs.motion_expression(anatomy, 'jaw_open', 0.5)
volume = anatomy.voxelize(anatomy.instance(None, expression), spacing_m=1e-3)
```

## Voxel file

| Key | Content |
| :--- | :--- |
| `labels` | `uint8` `[nx, ny, nz]` |
| `origin_m` | Position of the **centre** of voxel `[0, 0, 0]`, in metres |
| `spacing_m` | Voxel edge length, in metres |
| `label_names` | Name of each label, indexed by its number |
| `params_json` | Tissue parameters used |
| `identity`, `expression`, `joint_rotations`, `pharynx_closure` | The pose |

Axes are those of GNM: +x to the left of the head, +y up, +z to the front.

Labels: 0 `background`, 1 `skin`, 2 `fat`, 3 `muscle`, 4 `skull`, 5 `mandible`,
6 `teeth`, 7 `tongue`, 8 `oral_air`, 9 `pharyngeal_air`, 10 `ear_canal_air`,
11 `brain`, 12 `eye`, 13 `nasal_air`. `muscle` means all remaining soft tissue,
including gums, cartilage and glands. `nasal_air` includes two maxillary sinuses.

Overlaps go to the first match in this order: ear canal, teeth, gums and tooth
sockets, eye, skin, skull, mandible, nasal air, pharyngeal air, tissue behind the
gums and in the cheeks, tongue, tissue beside the tongue, oral air, brain,
orbital fat, fat, muscle. Inside the mouth floor the tongue root comes before the
gums; it does not replace skin or fat.

## How the tissues are made

* The neck, teeth, tongue, mouth and lid openings are closed with triangle fans.
  No GNM vertex moves, except those of the tongue as described below.
* Skin and fat are layers below the posed skin.
* Skull, brain, orbits, sinuses and airways are built from the resting face of
  an identity, so expressions do not change them. The skull lies at the
  tabulated depth below the skin, after the ears, nose tip, lips and lids have
  been smoothed away.
* The mandible is a set of thin plates placed from landmarks. It follows the
  rigid motion of the lower teeth.

### Resting tongue

The GNM tongue is a thin shell that rests low in a wide mouth. Used as it is, the
closed mouth holds five times the published amount of air, and the tongue is too
small. `AnatomyParams.correct_tongue` therefore (1) raises the tongue to 2 mm
below the palate (4 mm at the tip) and widens it, (2) adds a root down to the
hyoid region, 14 mm above the skin under the chin, and (3) fills the remaining
space beside and below the tongue with soft tissue of the cheeks and the floor of
the mouth.

**The correction is on by default and recommended**, above all for simulations
that depend on volumes. `correct_tongue=False` or `--nocorrect_tongue` gives the
GNM tongue without changes.

* The tongue vertices keep their order and follow all GNM tongue motions. The
  lower end of the root follows half of the jaw motion.
* The tongue stops at the palate, and swells or shrinks evenly to keep its
  volume.
* The tissue at the floor moves with the lower jaw and the tissue at the cheeks
  stays with the skull. When the jaw drops they separate, and air opens between
  them and above the tongue. A tongue that moves away leaves air behind.

### Cited values

| Value | Source |
| :--- | :--- |
| Skin-to-bone depth at 21 facial landmarks, 3.0 to 26.0 mm | Hona and Stephan, *Int J Legal Med* 138:519-535, 2024, [doi](https://doi.org/10.1007/s00414-023-03087-x), Table 3 |
| Vault thickness: frontal 8.0, parietal 7.0, temporal 4.7, occipital 8.0 mm | Thulung et al., *JNMA* 57(215):29-32, 2019, [doi](https://doi.org/10.31729/jnma.3949) |
| Facial skin 1.5 mm and lids 0.8 mm, inside the measured 0.76 to 1.97 mm dermis | Chopra et al., *Aesthet Surg J* 35(8):1007-1013, 2015, [doi](https://doi.org/10.1093/asj/sjv079) |
| Ear canal radius 3.29 mm; length 26 mm, between the means 23.6 and 29.9 mm | Cao et al., *J Otol* 21(4):222-230, 2026, [doi](https://doi.org/10.26599/JOTO.2026.9540077); Grewe et al., *Am J Audiol* 22(1):65-73, 2013 |

### Assumptions

These have no source: the positions of the landmarks on the GNM template (picked
by eye); depths at the temple, parietal, ear, mastoid, inion, neck, zygoma body
and lateral orbit; scalp skin; **all fat thicknesses** (35 % of the skin-to-bone
depth, 1 to 6 mm); skull base; mandible shape and thickness; gums; tooth depth;
the paths of the ear canal, pharynx and trachea and the size of the latter two;
nasal cavity, sinuses and orbits; cheeks resting against the side teeth; and
**all sizes of the tongue correction**, which were chosen so that both volumes
fall inside the published ranges.
Every default is documented in `anatomy_params.py`, where `ASSUMPTION` marks
these.

## Controlled pairs

![Controlled pairs](assets/readme/anatomy_pairs.png)

`make_pairs` writes for each pair `<pair>.npz` (voxels), `<pair>_report.json`
(displacements and volumes), `<pair>_meshes.npz` (closed tissue meshes of both
poses), `<pair>_skin.npz` and two PLY files (closed outer skin of both poses with the
same triangles, and the displacement of each vertex in mm). The common reference
is `neutral.npz`.

Each motion is the most probable one under the GNM expression prior that moves
the driven vertices by the requested amount. For the jaw, the joints are also
kept from rising: the statistics alone lift them by 4 mm, into the skull. The
amount is continuous and may be a fraction of a micrometre in the meshes.

RMS and largest displacement of the outer skin, in mm:

| Pair | Driven part | Lips | Chin | Cheek | Zygomatic | Parotid | Ears |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `jaw_open` | Incisors 10.0 down, 4.1 back; 6.4° | 10.16 / 15.16 | 11.88 / 15.25 | 5.91 / 11.91 | 1.01 / 2.45 | 2.02 / 4.51 | 0 / 0 |
| `lips_part` | Lip gap 3 wider | 0.94 / 1.49 | 0.61 / 0.91 | 0.27 / 0.61 | 0.19 / 0.35 | 0.24 / 0.37 | 0 / 0 |
| `lips_protrude` | Lips 3.0 forward | 3.00 / 3.19 | 0.89 / 1.74 | 1.18 / 2.18 | 0.30 / 0.98 | 1.26 / 2.18 | 0 / 0 |
| `tongue_*` | Tongue tip 5.0 forward, back, left, right; 4.5 up | 0 | 0 | 0 | 0 | 0 | 0 |

For `tongue_up` 5 mm are requested, but the tip meets the palate at 4.5 mm.

Volumes in cm³ at 1 mm:

| Pose | Tongue | Change | Oral air | Tongue, uncorrected | Oral air, uncorrected |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `neutral` | 55.6 | 0.0 % | 9.0 | 28.4 | 51.9 |
| `jaw_open` | 55.7 | +0.1 % | 28.1 | 28.9 | 76.1 |
| `lips_part` | 55.6 | 0.0 % | 9.0 | 28.4 | 52.2 |
| `lips_protrude` | 55.6 | -0.1 % | 9.5 | 28.4 | 53.1 |
| `tongue_up` | 55.6 | -0.1 % | 7.9 | 30.5 | 49.8 |
| `tongue_forward` | 55.7 | +0.1 % | 6.1 | 30.9 | 49.3 |
| `tongue_back` | 55.5 | -0.3 % | 11.8 | 26.0 | 54.4 |
| `tongue_left` | 55.4 | -0.4 % | 9.5 | 28.7 | 51.8 |
| `tongue_right` | 55.6 | -0.1 % | 9.5 | 28.3 | 51.9 |

### Skin motion near the ears is not learned

The GNM report (section 3.6 and figure 8) multiplies the scanned displacements
by a smooth region mask between 0 and 1 before the expression basis is computed.
The mask reaches zero at the ears. All ear vertices therefore have exactly zero
displacement in every lower-face component, although real ears and ear canals
move with the jaw. Directions near the ear come from data, but sizes are damped
by the mask. For unit normal coefficients, the RMS motion averages 0.00 mm within
4 mm of the ear, 0.05 mm at 8 to 12 mm, 0.55 mm at 20 to 24 mm and 1.15 mm at 28
to 32 mm. **Zero ear motion here is a property of the model, not a finding.** The
parotid and zygomatic values above are damped too, by an unknown amount.

## Sequences and small motions

`curves.json` holds one value per time step, for example
`{"times_s": [0, 0.1], "jaw_open": [0, 0.1], "head_yaw": [0, 5]}`. Names are
those of the pairs (mm), `head_` or `neck_` with `pitch`, `yaw` or `roll`
(degrees), and `pharynx_closure` (0 to 1). `meshes.npz` holds `times_s` and, for
each tissue, `<tissue>_triangles` and `<tissue>_vertices_m` `[frames, V, 3]`;
tissues that do not move have a single frame. A mesh is the **outer border** of
its tissue, so meshes nest and the label order above decides overlaps. The
teeth meshes include the gums. `mouth_floor` and `cheek_lining` are the soft
tissue beside the tongue; they come before `mouth_cavity`, which is oral air, and
after `tongue`.

Smallest motion that voxels show, measured on the skin under the chin while the
jaw opens:

| Voxels | One surface point | Mean over 18 cm² |
| :--- | :--- | :--- |
| 1 mm | about 1 mm (RMS error 0.4 mm at any larger motion) | 0.05 mm, within 0.01 mm |
| 0.5 mm | about 0.5 mm (RMS error 0.2 mm) | 0.025 mm, within 0.001 mm |

Below one voxel, most surface points do not change at all and a few jump by a
whole voxel. Use the meshes for such motions.

`--preset=swallow` and `--preset=head_turn` are rough imitations:

* **Swallow**: the tongue rises and moves back and the throat narrows. Order,
  timing and sizes are assumptions. The larynx, hyoid bone, soft palate and neck
  skin do not move, although they do in a real swallow.
* **Head turn**: the GNM head joint moves the skin as usual. The skull and all it
  carries turn rigidly, and the airway bends in between. There are no vertebrae.
  The neck joint is the root of GNM Head and turns everything, neck included.

## Checks

Measured on the neutral template at 1 mm; most are also tests.

| Check | Result |
| :--- | :--- |
| Capped surfaces | All closed, positive volume |
| Unlabelled voxels in the head, or enclosed background | 0 and 0 |
| Volume, 2 mm against 1 mm | Within 1.5 %, except ear canals -2.8 % |
| Voxels equal to their mirror image | 98.8 %; the template teeth are themselves asymmetric |
| Mandible against lower teeth, jaw open | Centroids differ by 0.07 mm, volume by 0.2 % |
| Tongue-only pairs, changed voxels outside tongue, oral air and tongue root | 0 for all five directions |
| Tongue volume in all pairs | Within 0.5 % of the resting volume |
| Sampled identities with random expressions | 6 of 6 labelled without holes |
| Six sampled resting identities | Tongue 47.0 to 57.8 cm³, oral air 7.2 to 9.0 cm³, all in range |

| Volume | cm³ | Published adult range (mean ± 2 SD) | |
| :--- | ---: | :--- | :--- |
| Brain and all other skull contents | 1347 | 1167 to 1702 ([2023](https://doi.org/10.17712/nsj.2023.3.20230005)) | ok |
| Both ear canals | 1.98 | 1.21 to 2.87 (Cao 2026) | ok |
| Pharynx, palate to chin | 16.7 | 2.2 to 21.5 ([Celikoglu 2014](https://doi.org/10.2319/101013-748.1)) | ok |
| Tongue | 55.6 | 32.9 to 61.2 ([Ding 2018](https://doi.org/10.1007/s10266-017-0335-0)) | ok; 28.4 uncorrected |
| Oral air | 9.0 | 0 to 10.0 (Ding 2018) | ok; 51.9 uncorrected |
| Both eyes | 25.7 | 7.1 to 14.1 ([Igbinedion 2013](https://doi.org/10.4103/1119-3077.113453)) | **too large** |

No published whole-tissue range was found for skull (663), mandible (60.9), teeth
(9.0, crowns only), skin (297), fat (755), muscle (2436) and nasal air (45.7), so
these are unchecked.

## Known faults

* The correction of the tongue reaches the published volumes, but its shape was
  not compared with images. Tongue and air are not split into muscles, saliva or
  glands, and the tongue is one region with its root.
* The tissue beside the tongue is rigid. When the jaw opens, a slot of air appears
  between its upper and lower part, where real cheeks would stretch.
* About a fifth of the resting oral air lies around the front teeth and behind
  the lips, because the GNM lips do not touch the teeth.
* The GNM eyes are 29 mm wide; real ones are about 24 mm.
* The muscles below the tongue are not separate from other `muscle`.
* There are no vertebrae, spinal canal, hyoid, larynx, thyroid, salivary glands,
  vessels, nerves, middle ear, or frontal and sphenoid sinuses. The neck is one
  block of soft tissue around an airway.
* The skull base and the back of the face are blocky, with sharp steps and too
  much solid bone. The skull has no foramen magnum or sutures. The nasal cavity
  has no conchae and does not open at the nostrils.
* Bone has no marrow or cortical layers, and the brain is one region that
  includes fluid and membranes.
* Teeth have no roots.
* In large jaw openings the rigid fit to the lower teeth leaves up to 0.5 mm at
  10 mm, because GNM motion is linear. Moving skin also changes about 0.2 % of
  the skull voxels.
* Jaw motion is a linear blend; the joint path was not compared with recordings.
