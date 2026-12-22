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


"""Closing of the open GNM Head surfaces without moving existing vertices."""

import dataclasses

import numpy as np


def edge_counts(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Returns the unique undirected edges and how many triangles use each."""
  edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                          triangles[:, [2, 0]]])
  return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def is_closed(triangles: np.ndarray) -> bool:
  """Whether every edge is shared by exactly two opposite triangles."""
  directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                             triangles[:, [2, 0]]])
  _, directed_count = np.unique(directed, axis=0, return_counts=True)
  _, count = edge_counts(triangles)
  return bool((count == 2).all() and (directed_count == 1).all())


def signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
  """Volume enclosed by a closed surface; positive if it faces outwards."""
  corners = np.asarray(vertices, np.float64)[triangles]
  corners = corners - corners.mean(axis=(0, 1))
  return float(
      np.einsum('ij,ij->', corners[:, 0],
                np.cross(corners[:, 1], corners[:, 2])) / 6.0)


def boundary_loops(triangles: np.ndarray) -> list[np.ndarray]:
  """Returns the ordered vertex loops along the open boundaries.

  Each loop follows the direction of the existing triangles.

  Args:
    triangles: Vertex indices with shape [T, 3].
  """
  directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                             triangles[:, [2, 0]]])
  present = set(map(tuple, directed.tolist()))
  following = {a: b for a, b in present if (b, a) not in present}
  loops = []
  while following:
    start = min(following)
    loop = [start]
    current = following.pop(start)
    while current != start:
      loop.append(current)
      current = following.pop(current)
    loops.append(np.array(loop))
  return loops


@dataclasses.dataclass(frozen=True)
class ClosedSurface:
  """A closed surface that reuses the GNM vertices and adds cap centres.

  Attributes:
    triangles: Indices into the GNM vertices followed by the added vertices.
    is_cap: Per-triangle mask of the added cap triangles.
    cap_index: Which boundary loop a cap triangle closes, -1 elsewhere.
    cap_sources: For each added vertex, the GNM vertices it is the mean of.
  """

  triangles: np.ndarray
  is_cap: np.ndarray
  cap_index: np.ndarray
  cap_sources: tuple[np.ndarray, ...]

  def vertices(self, gnm_vertices: np.ndarray) -> np.ndarray:
    """Appends the cap centres to the unchanged GNM vertices."""
    if not self.cap_sources:
      return np.asarray(gnm_vertices)
    centres = [gnm_vertices[source].mean(axis=0) for source in self.cap_sources]
    return np.concatenate([gnm_vertices, np.stack(centres)])


def close_surface(
    triangles: np.ndarray,
    num_vertices: int,
    template: np.ndarray | None = None,
    midline_centres: bool = False,
    flip: bool = False,
) -> ClosedSurface:
  """Closes every boundary loop with a triangle fan around one new vertex.

  Args:
    triangles: Triangles of an open surface.
    num_vertices: Number of GNM vertices; new vertices are numbered from here.
    template: Template vertices, needed for `midline_centres`.
    midline_centres: Centre each fan on the two loop vertices nearest to the mid
      plane (one above, one below) instead of on the whole loop. This follows
      the lips better than the centroid.
    flip: Reverse the orientation of the result.

  Returns:
    The closed surface.
  """
  caps, sources, owner = [], [], []
  for i, loop in enumerate(boundary_loops(triangles)):
    if midline_centres:
      if template is None:
        raise ValueError('`midline_centres` needs the template vertices.')
      points = template[loop]
      upper = points[:, 1] > points[:, 1].mean()
      source = np.array([
          loop[side][np.argmin(np.abs(points[side, 0]))]
          for side in (upper, ~upper)
      ])
    else:
      source = loop
    sources.append(source)
    centre = np.full(len(loop), num_vertices + i)
    caps.append(np.stack([np.roll(loop, -1), loop, centre], axis=1))
    owner.append(np.full(len(loop), i))
  cap = np.concatenate(caps) if caps else np.zeros((0, 3), triangles.dtype)
  all_triangles = np.concatenate([triangles, cap]).astype(np.int64)
  if flip:
    all_triangles = all_triangles[:, ::-1]
  cap_index = np.concatenate([np.full(len(triangles), -1), *owner])
  return ClosedSurface(all_triangles, cap_index >= 0, cap_index, tuple(sources))
