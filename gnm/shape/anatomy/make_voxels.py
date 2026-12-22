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


"""Command line tool that writes labelled voxel grids of GNM Head.

Example, a neutral head at 1 mm:

  python -m gnm.shape.anatomy.make_voxels --output=/tmp/neutral.npz
"""

from collections.abc import Sequence
import dataclasses
import json
import os

from absl import app
from absl import flags
from absl import logging
from gnm.shape import gnm_numpy
from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import head_anatomy
import numpy as np

_OUTPUT = flags.DEFINE_string('output', None, 'Voxel file (.npz) to write.')
_MODEL_PATH = flags.DEFINE_string(
    'model_path', None,
    'Local gnm_head.npz (v4). Downloaded or read from the cache if omitted.')
_SPACING_MM = flags.DEFINE_float(
    'spacing_mm', 1.0, 'Voxel edge length.', lower_bound=0.1)
_CROP_MM = flags.DEFINE_list(
    'crop_mm', None, 'Crop box: xmin,ymin,zmin,xmax,ymax,zmax in mm.')
_PARAMETERS = flags.DEFINE_string(
    'parameters', None,
    'Optional .npz with `identity` and/or `expression` parameters.')
_SEED = flags.DEFINE_integer(
    'identity_seed', None, 'Sample a random identity with this seed.')
_CORRECT_TONGUE = flags.DEFINE_bool(
    'correct_tongue', True,
    'Raise the resting tongue to the palate and give it a root. Without it the '
    'closed mouth holds far too much air.')


def load_anatomy() -> head_anatomy.HeadAnatomy:
  """Head anatomy selected by the command line flags."""
  return head_anatomy.HeadAnatomy(
      load_model(_MODEL_PATH.value),
      anatomy_params.AnatomyParams(correct_tongue=_CORRECT_TONGUE.value))


def load_model(path: str | None) -> gnm_numpy.GNM:
  """Loads GNM Head v4 from a file, or from the cache or CDN."""
  if path:
    return gnm_numpy.GNM.from_custom_file(path)
  return gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)


def save_volume(path: str, volume: head_anatomy.LabelVolume) -> None:
  """Writes a label volume as a compressed .npz file.

  Keys: `labels` uint8 [nx, ny, nz]; `origin_m`, the centre of voxel [0, 0, 0]
  in GNM coordinates; `spacing_m`, a scalar; `label_names`, indexed by label;
  `params_json`; and the pose as `identity`, `expression`, `joint_rotations` and
  `pharynx_closure`.

  Args:
    path: File to write.
    volume: Labelled voxel grid.
  """
  np.savez_compressed(
      path,
      labels=volume.labels,
      origin_m=volume.grid.origin_m,
      spacing_m=np.float64(volume.grid.spacing_m),
      label_names=np.array(anatomy_params.LABEL_NAMES),
      params_json=np.array(json.dumps(dataclasses.asdict(volume.params))),
      identity=np.array(volume.metadata['identity']),
      expression=np.array(volume.metadata['expression']),
      joint_rotations=np.array(volume.metadata['joint_rotations']),
      pharynx_closure=np.float64(volume.metadata['pharynx_closure']))


def _main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  anatomy = load_anatomy()
  identity = expression = None
  if _PARAMETERS.value:
    with np.load(_PARAMETERS.value) as data:
      identity = data['identity'] if 'identity' in data else None
      expression = data['expression'] if 'expression' in data else None
  if _SEED.value is not None:
    if identity is not None:
      raise app.UsageError('Give the identity by file or by seed, not both.')
    identity = np.random.default_rng(_SEED.value).normal(
        size=anatomy.gnm.identity_dim)
  crop = None
  if _CROP_MM.value:
    if len(_CROP_MM.value) != 6:
      raise app.UsageError('--crop_mm needs six numbers.')
    corners = np.array([float(c) for c in _CROP_MM.value]) * 1e-3
    crop = (corners[:3], corners[3:])
  volume = anatomy.voxelize(
      anatomy.instance(identity, expression), _SPACING_MM.value * 1e-3, crop)
  os.makedirs(os.path.dirname(os.path.abspath(_OUTPUT.value)), exist_ok=True)
  save_volume(_OUTPUT.value, volume)
  logging.info('Wrote %s with shape %s', _OUTPUT.value, volume.labels.shape)
  for name, value in volume.volumes_cm3().items():
    logging.info('%-15s %8.2f cm3', name, value)


if __name__ == '__main__':
  flags.mark_flag_as_required('output')
  app.run(_main)
