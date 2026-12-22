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


"""Voxel grids, exact inside tests and distances for closed triangle meshes."""

import dataclasses

import numpy as np
from scipy import ndimage
from scipy import spatial

# Rays are shifted by irrational-like fractions of a micrometre so that they do
# not pass exactly through mesh vertices or edges.
_RAY_SHIFT_M = np.array([1.2345e-7, 2.7183e-7])
# Threads of the nearest neighbour queries.
QUERY_WORKERS = 4


@dataclasses.dataclass(frozen=True)
class VoxelGrid:
  """A block of the world-aligned lattice with centres at (i + 0.5) * spacing.

  All grids of one spacing share the lattice, so a crop holds the same voxels as
  the full grid.

  Attributes:
    start: Lattice index of the first voxel.
    shape: Number of voxels along x, y and z.
    spacing_m: Voxel edge length.
  """

  start: tuple[int, int, int]
  shape: tuple[int, int, int]
  spacing_m: float

  @classmethod
  def covering(cls, lower_m, upper_m, spacing_m: float) -> 'VoxelGrid':
    """Smallest grid whose voxels cover the box from `lower_m` to `upper_m`."""
    lower = np.floor(np.asarray(lower_m) / spacing_m + 1e-6).astype(int)
    upper = np.ceil(np.asarray(upper_m) / spacing_m - 1e-6).astype(int)
    if (upper <= lower).any():
      raise ValueError('The box must have a positive size along each axis.')
    return cls(tuple(lower.tolist()), tuple((upper - lower).tolist()),
               float(spacing_m))

  @property
  def origin_m(self) -> np.ndarray:
    """World position of the centre of voxel [0, 0, 0]."""
    return (np.array(self.start) + 0.5) * self.spacing_m

  def points(self, index: np.ndarray) -> np.ndarray:
    """World positions of the centres of flat voxel indices."""
    ijk = np.stack(np.unravel_index(index, self.shape), axis=1)
    return self.origin_m + ijk * self.spacing_m


def winding_number(
    vertices: np.ndarray, triangles: np.ndarray, grid: VoxelGrid
) -> np.ndarray:
  """Integer winding number of a closed mesh at every voxel centre.

  One ray per (y, z) column is intersected with the triangles, and the signed
  crossings are summed along x.

  Args:
    vertices: Mesh vertices in metres.
    triangles: Triangles of a closed, outward-facing mesh.
    grid: Where to evaluate.

  Returns:
    An int8 array with the shape of `grid`; 1 inside a simple closed mesh.
  """
  nx, ny, nz = grid.shape
  spacing = grid.spacing_m
  corners = np.asarray(vertices, np.float64)[triangles]
  corners = (corners - grid.origin_m) / spacing
  corners[..., 1:] -= _RAY_SHIFT_M / spacing
  first = np.maximum(np.ceil(corners[..., 1:].min(axis=1)), 0).astype(int)
  last = np.minimum(np.floor(corners[..., 1:].max(axis=1)),
                    [ny - 1, nz - 1]).astype(int)
  size = np.maximum(last - first + 1, 0)
  count = size[:, 0] * size[:, 1]
  owner = np.repeat(np.arange(len(triangles)), count)
  offset = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
  j = first[owner, 0] + offset // np.maximum(size[owner, 1], 1)
  k = first[owner, 1] + offset % np.maximum(size[owner, 1], 1)

  a, b, c = corners[owner, 0], corners[owner, 1], corners[owner, 2]

  def edge(p, q):
    # Evaluated from the same end for both triangles of an edge, so that a ray
    # is never missed or counted twice because of rounding.
    swap = (p[:, 1] > q[:, 1]) | ((p[:, 1] == q[:, 1]) & (p[:, 2] > q[:, 2]))
    s = np.where(swap[:, None], q, p)
    e = np.where(swap[:, None], p, q)
    value = (e[:, 1] - s[:, 1]) * (k - s[:, 2]) - (e[:, 2] - s[:, 2]) * (
        j - s[:, 1])
    return np.where(swap, -value, value)

  wa, wb, wc = edge(b, c), edge(c, a), edge(a, b)
  area = wa + wb + wc
  hit = ((wa > 0) & (wb > 0) & (wc > 0)) | ((wa < 0) & (wb < 0) & (wc < 0))
  j, k, area = j[hit], k[hit], area[hit]
  x = (wa[hit] * a[hit, 0] + wb[hit] * b[hit, 0] + wc[hit] * c[hit, 0]) / area
  i = np.clip(np.ceil(x), 0, nx).astype(int)
  crossings = np.bincount(
      np.ravel_multi_index((i, j, k), (nx + 1, ny, nz)),
      weights=-np.sign(area), minlength=(nx + 1) * ny * nz)
  crossings = np.rint(crossings).astype(np.int8).reshape(nx + 1, ny, nz)
  return np.cumsum(crossings[:nx], axis=0, dtype=np.int8)


def sample_surface(
    vertices: np.ndarray, triangles: np.ndarray, spacing_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Places regular samples on each triangle.

  Args:
    vertices: Mesh vertices.
    triangles: Triangles to sample.
    spacing_m: Largest distance between neighbouring samples.

  Returns:
    Sample positions [S, 3], the triangle of each sample [S] and its barycentric
    weights [S, 3].
  """
  corners = np.asarray(vertices, np.float64)[triangles]
  longest = np.linalg.norm(
      corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
  steps = np.maximum(np.ceil(longest / spacing_m), 1).astype(int)
  points, owners, weights = [], [], []
  for n in np.unique(steps):
    index = np.flatnonzero(steps == n)
    u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij')
    keep = u + v <= n
    bary = np.stack([u[keep], v[keep], n - u[keep] - v[keep]], axis=1) / n
    points.append(np.einsum('sk,tkd->tsd', bary, corners[index]).reshape(-1, 3))
    owners.append(np.repeat(index, len(bary)))
    weights.append(np.tile(bary, (len(index), 1)))
  return (np.concatenate(points), np.concatenate(owners),
          np.concatenate(weights))


def nearest(
    samples: np.ndarray, points: np.ndarray, limit_m: float = np.inf
) -> tuple[np.ndarray, np.ndarray]:
  """Distance to, and index of, the nearest sample of each point.

  Args:
    samples: Positions to search.
    points: Query positions.
    limit_m: Points farther than this get an infinite distance and index 0.
  """
  tree = spatial.cKDTree(samples, compact_nodes=False, balanced_tree=False)
  distance, index = tree.query(
      points, distance_upper_bound=limit_m, workers=QUERY_WORKERS)
  return distance, np.where(np.isfinite(distance), index, 0)


def nearest_within(
    samples: np.ndarray, points: np.ndarray, limit_m: float
) -> tuple[np.ndarray, np.ndarray]:
  """Same as `nearest` with a limit, but faster if most points are far away.

  Points are first sorted into cells, and only cells within reach of a sample
  are searched.

  Args:
    samples: Positions to search.
    points: Query positions.
    limit_m: Points farther than this get an infinite distance and index 0.
  """
  distance = np.full(len(points), np.inf)
  index = np.zeros(len(points), np.int64)
  if points.size == 0:
    return distance, index
  lower, upper = points.min(axis=0) - limit_m, points.max(axis=0) + limit_m
  used = np.flatnonzero(((samples >= lower) & (samples <= upper)).all(axis=1))
  if used.size == 0:
    return distance, index
  cell = limit_m / 3
  shape = tuple(np.floor((upper - lower) / cell).astype(int) + 1)
  reach = np.zeros(shape, bool)
  reach[tuple(np.floor((samples[used] - lower) / cell).astype(int).T)] = True
  # Two points at most `limit_m` apart lie in cells whose indices differ by less
  # than 3 + sqrt(3).
  offset = np.arange(-4, 5)
  ball = (offset[:, None, None] ** 2 + offset[:, None] ** 2 + offset**2) <= (
      (3 + 3**0.5) ** 2)
  reach = ndimage.binary_dilation(reach, ball)
  near = np.flatnonzero(
      reach[tuple(np.floor((points - lower) / cell).astype(int).T)])
  distance[near], found = nearest(samples[used], points[near], limit_m)
  index[near] = np.where(np.isfinite(distance[near]), used[found], 0)
  return distance, index


def interpolate(
    field: np.ndarray, grid: VoxelGrid, points: np.ndarray
) -> np.ndarray:
  """Trilinear interpolation of a lattice field, clamped at the borders."""
  position = (points - grid.origin_m) / grid.spacing_m
  position = np.clip(position, 0, np.array(grid.shape) - 1.001)
  base = position.astype(np.int64)
  fraction = (position - base).astype(np.float32)
  flat = field.reshape(-1)
  ny, nz = grid.shape[1:]
  start = (base[:, 0] * ny + base[:, 1]) * nz + base[:, 2]
  result = np.zeros(len(points), np.float32)
  for dx in (0, 1):
    for dy in (0, 1):
      for dz in (0, 1):
        weight = np.ones(len(points), np.float32)
        for axis, step in enumerate((dx, dy, dz)):
          weight *= fraction[:, axis] if step else 1 - fraction[:, axis]
        result += weight * flat[start + (dx * ny + dy) * nz + dz]
  return result
