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


"""Fuller tongue with a root for the anatomy add-on.

The tongue of GNM Head is a thin shell that rests low in the mouth and ends at
the mouth floor. Here its upper side is raised to just below the palate, its
sides are widened, and a root is added that reaches down to the hyoid region.
The GNM vertices and their order are kept, so all GNM tongue motions still
apply.

A muscular tongue hardly changes its volume. Each pose is therefore swollen or
shrunk by a small even amount until the mesh has the volume of the resting one.
"""

import dataclasses

from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import voxel_grid
import numpy as np
from scipy import ndimage
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

_MM = 1e-3
_ROOT_RINGS = 10


@dataclasses.dataclass(frozen=True)
class HeightMap:
  """Height of the palate over a horizontal lattice of the upright head.

  Attributes:
    height: Heights [nx, nz] in metres.
    origin: x and z of the first sample.
    spacing: Distance between samples.
    front: Positions with a larger z are not limited.
  """

  height: np.ndarray
  origin: np.ndarray
  spacing: float
  front: float

  def __call__(self, points: np.ndarray) -> np.ndarray:
    position = (points[:, [0, 2]] - self.origin) / self.spacing
    return ndimage.map_coordinates(
        self.height, position.T, order=1, mode='nearest')


def palate_height(
    air: np.ndarray, grid: voxel_grid.VoxelGrid, start_y: float, front: float
) -> HeightMap:
  """Finds the roof over the free space of the mouth.

  Args:
    air: Mask of the mouth without a tongue.
    grid: Lattice of `air`.
    start_y: Height in the free space from which to look upwards.
    front: Largest z at which the palate limits the tongue.
  """
  first = max(round((start_y - grid.origin_m[1]) / grid.spacing_m), 0)
  above = air[:, first:]
  # Voxels that are free all the way up from the first free one.
  lowest = above.argmax(axis=1)
  steps = np.arange(above.shape[1])[None, :, None]
  blocked = ~above & (steps >= lowest[:, None])
  top = np.where(blocked.any(axis=1), blocked.argmax(axis=1), above.shape[1])
  height = grid.origin_m[1] + (first + top - 0.5) * grid.spacing_m
  missing = ~above.any(axis=1)
  if missing.all():
    raise ValueError('The mouth has no free space.')
  nearest = ndimage.distance_transform_edt(
      missing, return_distances=False, return_indices=True)
  height = height[tuple(nearest)]
  height = ndimage.gaussian_filter(ndimage.grey_erosion(height, 3), 1.5)
  return HeightMap(height, grid.origin_m[[0, 2]], grid.spacing_m, front)


@dataclasses.dataclass(frozen=True)
class TongueTopology:
  """Fixed connectivity: the GNM tongue followed by the rings of the root.

  Attributes:
    gnm_index: GNM vertices of the tongue; they come first in the mesh.
    open_triangles: Triangles of the GNM tongue in mesh numbering.
    loop: Mesh vertices around the open base.
    triangles: Triangles of the closed mesh.
  """

  gnm_index: np.ndarray
  open_triangles: np.ndarray
  loop: np.ndarray
  triangles: np.ndarray

  @classmethod
  def create(cls, gnm_triangles: np.ndarray) -> 'TongueTopology':
    """Closes the tongue with a root."""
    index, inverse = np.unique(gnm_triangles, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    loop = surface_closing.boundary_loops(triangles)[0]
    n = len(loop)
    rings = [loop] + [len(index) + n * r + np.arange(n)
                      for r in range(_ROOT_RINGS)]
    parts = [triangles]
    for upper, lower in zip(rings[:-1], rings[1:]):
      a, b = upper, np.roll(upper, -1)
      c, d = lower, np.roll(lower, -1)
      parts += [np.stack([b, a, c], 1), np.stack([b, c, d], 1)]
    end = np.full(n, len(index) + n * _ROOT_RINGS)
    parts.append(np.stack([np.roll(rings[-1], -1), rings[-1], end], 1))
    return cls(index, triangles, loop, np.concatenate(parts))


def _tip_weight(z, start) -> np.ndarray:
  """Rises smoothly from 0 to 1 over 20 mm in front of `start`."""
  weight = np.clip((z - start) / (20 * _MM), 0, 1)
  return weight * weight * (3 - 2 * weight)


def _normals(vertices, triangles) -> np.ndarray:
  corner = vertices[triangles]
  face = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
  normals = np.zeros_like(vertices)
  for k in range(3):
    np.add.at(normals, triangles[:, k], face)
  return normals / np.maximum(
      np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)


@dataclasses.dataclass(frozen=True)
class RestingTongue:
  """Corrected tongue of one identity.

  Attributes:
    topology: Mesh connectivity.
    offset: Correction of each GNM tongue vertex, in the frame of the lower jaw.
    swell: How much each mesh vertex takes part in keeping the volume.
    palate: Height the tongue cannot pass.
    root_centre: Middle of the lower end of the root in the resting head.
    params: Tissue parameters.
    tip_start: z behind which the tongue is far from its tip.
    volume: Volume of the resting mesh in cubic metres.
    vertices: Resting mesh.
  """

  topology: TongueTopology
  offset: np.ndarray
  swell: np.ndarray
  palate: HeightMap
  root_centre: np.ndarray
  params: anatomy_params.AnatomyParams
  tip_start: float
  volume: float = 0.0
  vertices: np.ndarray | None = None

  def rest_gap(self, z: np.ndarray) -> np.ndarray:
    """Distance between the resting tongue and the palate in metres."""
    p = self.params
    return _MM * (p.tongue_palate_gap_mm + _tip_weight(z, self.tip_start) * (
        p.tongue_tip_gap_mm - p.tongue_palate_gap_mm))

  def _shape(self, tongue, jaw) -> np.ndarray:
    """Corrected mesh before the volume is restored."""
    p = self.params
    body = jaw.apply(jaw.apply_inverse(tongue) + self.offset)
    loop = body[self.topology.loop]
    middle = loop.mean(axis=0)
    follow = p.root_jaw_follow
    end = (1 - follow) * self.root_centre + follow * jaw.apply(
        self.root_centre)
    arm = loop - middle
    angle = np.arctan2(arm[:, 2] / np.ptp(loop[:, 2]),
                       arm[:, 0] / np.ptp(loop[:, 0]))
    end_ring = np.stack([
        p.root_end_half_width_mm * np.cos(angle), np.zeros(len(loop)),
        p.root_end_half_depth_mm * np.sin(angle)], axis=1) * _MM
    waist = p.root_waist
    rings = []
    for t in np.linspace(0, 1, _ROOT_RINGS + 1)[1:]:
      # The root narrows quickly below the tongue, then tapers to its end.
      narrow = waist + (1 - waist) * (1 - t) ** 6
      ring = (1 - t) * narrow * arm + t * end_ring
      rings.append((1 - t) * middle + t * end + ring)
    return np.concatenate([body, *rings, end[None]])

  def _limit(self, vertices) -> np.ndarray:
    """Stops the tongue at the palate."""
    count = len(self.topology.gnm_index)
    result = vertices.copy()
    limited = result[:count, 2] < self.palate.front
    roof = self.palate(result[:count]) - self.params.tongue_contact_gap_mm * _MM
    result[:count, 1] = np.where(
        limited, np.minimum(result[:count, 1], roof), result[:count, 1])
    return result

  def pose(self, tongue: np.ndarray, jaw) -> np.ndarray:
    """Corrects a posed GNM tongue in the upright head.

    Args:
      tongue: Posed GNM vertices `topology.gnm_index`.
      jaw: Rigid motion of the lower jaw.

    Returns:
      Vertices of the closed mesh.
    """
    triangles = self.topology.triangles
    shape = self._shape(tongue, jaw)
    if self.vertices is None:
      return self._limit(shape)
    direction = self.swell[:, None] * _normals(shape, triangles)
    corner = shape[triangles]
    area = np.linalg.norm(np.cross(
        corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1) / 2
    slope = float((area * self.swell[triangles].mean(axis=1)).sum())
    amount = 0.0
    for _ in range(12):
      result = self._limit(shape + amount * direction)
      error = self.volume - surface_closing.signed_volume(result, triangles)
      if abs(error) < 1e-13:
        break
      amount += error / slope
    return result


def fit(
    tongue: np.ndarray,
    template: np.ndarray,
    topology: TongueTopology,
    palate: HeightMap,
    root_centre: np.ndarray,
    still,
    params: anatomy_params.AnatomyParams,
) -> RestingTongue:
  """Raises and widens the resting tongue of an identity.

  Args:
    tongue: Resting GNM tongue vertices of the identity.
    template: The same vertices of the GNM template, which select the regions.
    topology: Mesh connectivity.
    palate: Height of the palate.
    root_centre: Middle of the lower end of the root.
    still: Identity rigid motion.
    params: Tissue parameters.
  """
  p = params
  normal = _normals(template, topology.open_triangles)
  base_top = template[topology.loop, 1].max()
  tip_z = template[:, 2].max()
  high = template[:, 1] > base_top + 5 * _MM
  upper = high & (normal[:, 1] > 0.3)
  fixed = (template[:, 1] < base_top + 2 * _MM) | (normal[:, 1] < -0.3)
  fixed[topology.loop] = True
  tip = _tip_weight(template[:, 2], tip_z - 30 * _MM)

  edges, _ = surface_closing.edge_counts(topology.open_triangles)
  both = np.concatenate([edges, edges[:, ::-1]])
  count = len(tongue)
  adjacency = sparse.csr_matrix(
      (np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(count, count))
  average = sparse.diags(1 / np.asarray(adjacency.sum(axis=1)).ravel()) @ (
      adjacency)

  def spread(values):
    """Extends values from the upper side to the fixed base, then smooths."""
    known = upper | fixed
    free = np.flatnonzero(~known)
    values = np.where(fixed, 0.0, values)
    system = sparse.eye(len(free)) - average[free][:, free]
    values[free] = sparse_linalg.spsolve(
        system.tocsc(), average[free][:, np.flatnonzero(known)] @ values[known])
    for _ in range(4):
      values = np.where(fixed, 0.0, 0.5 * values + 0.5 * (average @ values))
    return values

  offset = np.zeros_like(tongue)
  centre = tongue[topology.loop, 0].mean()
  side = np.abs(tongue[:, 0] - centre)
  levels = np.linspace(tongue[:, 2].min(), tongue[:, 2].max(), 25)
  half = np.array([
      side[np.abs(tongue[:, 2] - z) < 4 * _MM].max() for z in levels])
  half = np.interp(tongue[:, 2], levels, ndimage.gaussian_filter1d(half, 1.0))
  offset[:, 0] = (tongue[:, 0] - centre) / half * spread(_MM * (
      p.tongue_widen_mm + tip * (p.tongue_tip_widen_mm - p.tongue_widen_mm)))
  offset[:, 2] = spread(tip * p.tongue_tip_forward_mm * _MM)
  tip_start = tongue[:, 2].max() - 30 * _MM
  result = RestingTongue(
      topology, offset, np.empty(0), palate, root_centre, p, tip_start)
  gap = result.rest_gap(tongue[:, 2])
  roof = palate(tongue + offset)
  offset[:, 1] = spread(np.clip(roof - gap - tongue[:, 1], -3e-3, 18e-3))
  # Smoothing must not push the upper side into the gap.
  offset[:, 1] = np.where(upper, np.minimum(
      offset[:, 1], np.maximum(roof - gap - tongue[:, 1], 0)), offset[:, 1])

  root = _ROOT_RINGS * len(topology.loop) + 1
  swell = np.concatenate([1 - tip, np.ones(root)])
  swell[-1] = 0
  result = dataclasses.replace(result, offset=offset, swell=swell)
  vertices = result.pose(tongue, still)
  return dataclasses.replace(
      result, vertices=vertices,
      volume=surface_closing.signed_volume(vertices, topology.triangles))
