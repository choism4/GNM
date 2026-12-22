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


"""Command line tool that writes a time sequence of GNM Head poses.

It writes `meshes.npz` with closed tissue meshes of fixed topology, and voxel
grids of every pose if asked to.

Examples:

  python -m gnm.shape.anatomy.make_sequence --preset=swallow --output_dir=/tmp/s
  python -m gnm.shape.anatomy.make_sequence --curves=c.json --output_dir=/tmp/c

where c.json holds one amplitude per time step, for example
{"times_s": [0, 0.1, 0.2], "jaw_open": [0, 0.1, 0.2], "tongue_up": [0, 1, 2]}.
"""

from collections.abc import Sequence
import json
import os

from absl import app
from absl import flags
from absl import logging
from gnm.shape.anatomy import head_anatomy
from gnm.shape.anatomy import make_voxels
from gnm.shape.anatomy import pose_sequences
from gnm.shape.anatomy import tissue_meshes

_FOLDER = flags.DEFINE_string('output_dir', None, 'Folder to write to.')
_CURVES = flags.DEFINE_string('curves', None, 'JSON file with the curves.')
_PRESET = flags.DEFINE_enum(
    'preset', None, ['swallow', 'head_turn'], 'Built-in approximate sequence.')
_STEPS = flags.DEFINE_integer(
    'steps', 21, 'Number of poses of a preset.', lower_bound=2)
_FRAMES = flags.DEFINE_bool(
    'voxels', False, 'Also write frame_0000.npz and so on.')


def _main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  if (_CURVES.value is None) == (_PRESET.value is None):
    raise app.UsageError('Give either --curves or --preset.')
  if _CURVES.value:
    with open(_CURVES.value, encoding='utf-8') as file:
      curves = json.load(file)
    if 'times_s' not in curves:
      raise app.UsageError('The curves need `times_s`.')
    times = curves.pop('times_s')
    if any(len(values) != len(times) for values in curves.values()):
      raise app.UsageError('Every curve needs as many values as `times_s`.')
  elif _PRESET.value == 'swallow':
    times, curves = pose_sequences.swallow_curves(_STEPS.value)
  else:
    times, curves = pose_sequences.head_turn_curves(_STEPS.value)
  folder = _FOLDER.value
  os.makedirs(folder, exist_ok=True)
  anatomy = head_anatomy.HeadAnatomy(
      make_voxels.load_model(flags.FLAGS.model_path))
  heads = pose_sequences.pose_sequence(anatomy, curves)
  meshes = tissue_meshes.TissueMeshes(anatomy)
  meshes.save_sequence(os.path.join(folder, 'meshes.npz'), heads, times)
  if _FRAMES.value:
    grid = anatomy.default_grid(
        *heads, spacing_m=flags.FLAGS.spacing_mm * 1e-3)
    for i, head in enumerate(heads):
      make_voxels.save_volume(
          os.path.join(folder, f'frame_{i:04d}.npz'),
          anatomy.voxelize(head, grid=grid))
  logging.info('Wrote %d poses to %s', len(heads), folder)


if __name__ == '__main__':
  flags.mark_flag_as_required('output_dir')
  app.run(_main)
