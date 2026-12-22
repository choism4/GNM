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


"""Pictures of labelled voxel slices."""

from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import head_anatomy
import cv2
import numpy as np

# One RGB colour per label, in label order.
LABEL_COLORS = np.array([
    (255, 255, 255), (242, 201, 172), (255, 224, 128), (192, 80, 77),
    (225, 220, 200), (125, 155, 195), (45, 45, 140), (255, 102, 170),
    (190, 238, 255), (51, 153, 255), (0, 190, 90), (176, 160, 176),
    (0, 140, 140), (95, 215, 230)], np.uint8)


def slice_image(
    volume: head_anatomy.LabelVolume, axis: int, position_m: float,
    scale: int = 1,
) -> np.ndarray:
  """Colours one slice.

  Args:
    volume: Labelled voxel grid.
    axis: 0 for a sagittal, 1 for an axial and 2 for a coronal slice.
    position_m: Position along the axis.
    scale: Pixels per voxel.

  Returns:
    An RGB image. Up is +y, or +z (front) for an axial slice; +x points right.
  """
  grid = volume.grid
  index = round((position_m - grid.origin_m[axis]) / grid.spacing_m)
  if not 0 <= index < grid.shape[axis]:
    raise ValueError('The slice is outside the grid.')
  labels = np.take(volume.labels, index, axis=axis)
  if axis != 0:
    labels = labels.T
  image = LABEL_COLORS[labels[::-1]]
  return np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)


def _write(image, text, origin, size=0.5):
  cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, size, (30, 30, 30),
              1, cv2.LINE_AA)


def slice_sheet(
    volume: head_anatomy.LabelVolume, axis: int, positions_m, scale: int = 1
) -> np.ndarray:
  """Puts several slices next to each other above a colour legend."""
  name = ('sagittal x', 'axial y', 'coronal z')[axis]
  tiles = []
  for position in positions_m:
    picture = slice_image(volume, axis, position, scale)
    tile = np.pad(picture, ((26, 4), (4, 4), (0, 0)), constant_values=255)
    tile = np.ascontiguousarray(tile)
    _write(tile, f'{name} = {position * 1e3:.0f} mm', (8, 18))
    tiles.append(tile)
  sheet = np.concatenate(tiles, axis=1)
  columns = max(1, sheet.shape[1] // 150)
  names = anatomy_params.LABEL_NAMES[1:]
  rows = -(-len(names) // columns)
  legend = np.full((rows * 22 + 6, sheet.shape[1], 3), 255, np.uint8)
  for i, label in enumerate(names):
    x, y = (i % columns) * 150 + 8, (i // columns) * 22 + 4
    color = tuple(int(c) for c in LABEL_COLORS[i + 1])
    cv2.rectangle(legend, (x, y), (x + 14, y + 14), color, -1)
    cv2.rectangle(legend, (x, y), (x + 14, y + 14), (90, 90, 90), 1)
    _write(legend, label, (x + 20, y + 12), 0.42)
  return np.concatenate([sheet, legend])


def save(path: str, image: np.ndarray) -> None:
  """Writes an RGB image."""
  if not cv2.imwrite(path, image[..., ::-1]):
    raise OSError(f'Could not write {path}')
