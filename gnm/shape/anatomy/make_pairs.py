# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Command line tool that writes controlled pose pairs of GNM Head.

For every pair it writes the voxel grid of the moved pose, the closed outer skin
of both poses, the displacement between them, and closed meshes of all tissues.
All poses share one grid and one neutral reference, `neutral.npz`.

Example:

  python -m gnm.shape.anatomy.make_pairs --output_dir=/tmp/pairs
"""

from collections.abc import Sequence
import json
import os

from absl import app
from absl import flags
from absl import logging
from gnm.shape.anatomy import controlled_pairs
from gnm.shape.anatomy import head_anatomy
from gnm.shape.anatomy import make_voxels
from gnm.shape.anatomy import tissue_meshes
import numpy as np
import trimesh

_OUTPUT_DIR = flags.DEFINE_string('output_dir', None, 'Folder to write to.')
_PAIRS = flags.DEFINE_list(
    'pairs', list(controlled_pairs.PAIR_SPECS), 'Pairs to write.')
_SCALE = flags.DEFINE_float(
    'scale', 1.0, 'Amplitude relative to the full size of each pair.')
_VOXELS = flags.DEFINE_bool(
    'voxels', True, 'Write voxel grids as well as skin meshes.')


def write_skin(
    folder: str,
    name: str,
    skin: controlled_pairs.OuterSkin,
    base: head_anatomy.HeadInstance,
    moved: head_anatomy.HeadInstance,
) -> None:
  """Writes both closed skins and the displacement between them.

  Args:
    folder: Output folder.
    name: Pair name.
    skin: Outer skin topology.
    base: Reference pose.
    moved: Changed pose.
  """
  before, after = skin.vertices(base), skin.vertices(moved)
  vector_mm = (after - before) * 1e3
  np.savez_compressed(
      os.path.join(folder, f'{name}_skin.npz'),
      triangles=skin.triangles.astype(np.int32),
      vertices_a_m=before,
      vertices_b_m=after,
      displacement_mm=np.linalg.norm(vector_mm, axis=1),
      displacement_vector_mm=vector_mm,
      gnm_vertex_index=skin.gnm_index.astype(np.int32),
      triangle_is_cap=skin.is_cap)
  for suffix, vertices in (('a', before), ('b', after)):
    trimesh.Trimesh(vertices, skin.triangles, process=False).export(
        os.path.join(folder, f'{name}_skin_{suffix}.ply'))


def _main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  unknown = set(_PAIRS.value) - set(controlled_pairs.PAIR_SPECS)
  if unknown:
    raise app.UsageError(f'Unknown pairs: {sorted(unknown)}')
  folder = _OUTPUT_DIR.value
  os.makedirs(folder, exist_ok=True)
  anatomy = make_voxels.load_anatomy()
  base = anatomy.instance()
  # The grid covers every known pair, so that separate runs share it.
  heads = {
      name: anatomy.instance(None, controlled_pairs.motion_expression(
          anatomy, name, _SCALE.value * spec.amount_mm))
      for name, spec in controlled_pairs.PAIR_SPECS.items()}
  grid = anatomy.default_grid(
      base, *heads.values(), spacing_m=flags.FLAGS.spacing_mm * 1e-3)
  neutral = None
  if _VOXELS.value:
    neutral = anatomy.voxelize(base, grid=grid)
    make_voxels.save_volume(os.path.join(folder, 'neutral.npz'), neutral)
  skin = controlled_pairs.outer_skin(anatomy)
  meshes = tissue_meshes.TissueMeshes(anatomy)
  for name in _PAIRS.value:
    head = heads[name]
    write_skin(folder, name, skin, base, head)
    meshes.save_sequence(
        os.path.join(folder, f'{name}_meshes.npz'), [base, head], [0.0, 1.0])
    report = controlled_pairs.displacement_report(anatomy, base, head)
    if neutral is not None:
      volume = anatomy.voxelize(head, grid=grid)
      make_voxels.save_volume(os.path.join(folder, f'{name}.npz'), volume)
      report['volumes_cm3'] = {
          'neutral': neutral.volumes_cm3(), 'moved': volume.volumes_cm3()}
    with open(os.path.join(folder, f'{name}_report.json'), 'w',
              encoding='utf-8') as file:
      json.dump(report, file, indent=2)
    logging.info('Wrote pair %s', name)


if __name__ == '__main__':
  flags.mark_flag_as_required('output_dir')
  app.run(_main)
