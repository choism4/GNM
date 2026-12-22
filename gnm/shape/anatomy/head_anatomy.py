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


"""Labelled tissue volumes for GNM Head identities and expressions.

The skull, brain, mandible shape, orbits and airways are built once per identity
from the resting face. Skin and fat follow the posed face, the mandible follows
the lower teeth rigidly, and soft tissue fills what is left.
"""

from collections.abc import Mapping
import dataclasses
import functools
from typing import Any

from gnm.shape import gnm_numpy
from gnm.shape.anatomy import anatomy_params
from gnm.shape.anatomy import surface_closing
from gnm.shape.anatomy import tongue_model
from gnm.shape.anatomy import voxel_grid
import numpy as np
from scipy import ndimage
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

Label = anatomy_params.Label

_MM = 1e-3
# Spacing of the lattice that stores the smooth depth fields of the skull.
_FIELD_SPACING_M = 2e-3
_SURFACE_SAMPLE_M = 0.5e-3
_EXACT_DEPTH_M = 16e-3
_OUTSIDE_LIMIT_M = 20e-3
# Free space around the head in the default grid.
_MARGIN_M = 4e-3
# Largest number of voxels labelled at once; larger grids are split along x.
_MAX_BLOCK_VOXELS = 25_000_000


@dataclasses.dataclass(frozen=True)
class RigidTransform:
  """Maps x to rotation @ x + translation."""

  rotation: np.ndarray
  translation: np.ndarray
  max_residual_m: float = 0.0

  def apply(self, points: np.ndarray) -> np.ndarray:
    return points @ self.rotation.T + self.translation

  def apply_inverse(self, points: np.ndarray) -> np.ndarray:
    return (points - self.translation) @ self.rotation

  def after(self, first: 'RigidTransform') -> 'RigidTransform':
    """The motion that applies `first` and then this one."""
    return RigidTransform(self.rotation @ first.rotation,
                          self.apply(first.translation))


def fit_rigid(source: np.ndarray, target: np.ndarray) -> RigidTransform:
  """Least-squares rotation and translation from `source` to `target`."""
  source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
  u, _, vt = np.linalg.svd((source - source_mean).T @ (target - target_mean))
  sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
  rotation = vt.T @ sign @ u.T
  result = RigidTransform(rotation, target_mean - rotation @ source_mean)
  residual = np.linalg.norm(result.apply(source) - target, axis=1).max()
  return dataclasses.replace(result, max_residual_m=float(residual))


@dataclasses.dataclass(frozen=True)
class LabelVolume:
  """A labelled voxel grid.

  Attributes:
    labels: Labels [nx, ny, nz] of type uint8; see `anatomy_params.Label`.
    grid: Position of the voxels.
    params: Tissue parameters used.
    metadata: JSON-compatible description of the inputs.
  """

  labels: np.ndarray
  grid: voxel_grid.VoxelGrid
  params: anatomy_params.AnatomyParams
  metadata: Mapping[str, Any]

  def volumes_cm3(self) -> dict[str, float]:
    """Volume of each tissue, without the background."""
    count = np.bincount(self.labels.reshape(-1),
                        minlength=len(anatomy_params.LABEL_NAMES))
    voxel_cm3 = (self.grid.spacing_m * 100) ** 3
    return {name: float(count[i] * voxel_cm3)
            for i, name in enumerate(anatomy_params.LABEL_NAMES) if i}


def _smoothstep(x: np.ndarray, low: float, high: float) -> np.ndarray:
  t = np.clip((x - low) / (high - low), 0, 1)
  return t * t * (3 - 2 * t)


def _polyline_distance(
    points: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Distance to a polyline and the fractional node index of the foot point."""
  best = np.full(len(points), np.inf)
  where = np.zeros(len(points))
  for i, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
    t = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    distance = np.linalg.norm(points - a - t[:, None] * (b - a), axis=1)
    closer = distance < best
    best = np.where(closer, distance, best)
    where = np.where(closer, i + t, where)
  return best, where


def _lattice_distance(
    samples: np.ndarray, inside: np.ndarray, grid: voxel_grid.VoxelGrid
) -> tuple[np.ndarray, np.ndarray]:
  """Unsigned distance to, and index of, the nearest skin sample.

  The search is exact up to `_EXACT_DEPTH_M` below the skin. Deeper voxels take
  the sample nearest to their closest outside voxel, which is accurate to about
  one lattice spacing and much faster.

  Args:
    samples: Samples of the skin.
    inside: Which lattice points are inside.
    grid: The lattice.
  """
  rough, closest = ndimage.distance_transform_edt(
      inside, sampling=grid.spacing_m, return_indices=True)
  rough = rough.reshape(-1)
  points = grid.points(np.arange(rough.size))
  shallow = rough < _EXACT_DEPTH_M
  distance = np.full(rough.size, _OUTSIDE_LIMIT_M)
  near = np.zeros(rough.size, np.int64)
  distance[shallow], near[shallow] = voxel_grid.nearest_within(
      samples, points[shallow], _EXACT_DEPTH_M + 2 * grid.spacing_m)
  distance = np.where(np.isfinite(distance), distance, _OUTSIDE_LIMIT_M)
  source = np.ravel_multi_index(
      tuple(closest.reshape(3, -1)[:, ~shallow]), grid.shape)
  near[~shallow] = near[source]
  distance[~shallow] = np.linalg.norm(
      points[~shallow] - samples[near[~shallow]], axis=1)
  return distance, near


@dataclasses.dataclass(frozen=True)
class _Mandible:
  """Mandible of one identity in its resting position, as sampled plates."""

  samples: np.ndarray
  half_thickness: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Mouth:
  """Corrected resting mouth of one identity.

  Attributes:
    tongue: Corrected tongue.
    grid: Lattice of the tissue fields.
    floor: Tissue beside and below the tongue that moves with the lower jaw,
      from 0 to 1.
    cheek: Tissue beside the tongue that stays with the upper jaw, from 0 to 1.
  """

  tongue: tongue_model.RestingTongue
  grid: voxel_grid.VoxelGrid
  floor: np.ndarray
  cheek: np.ndarray


@dataclasses.dataclass(frozen=True)
class _Resting:
  """Everything that depends on the identity but not on the expression.

  Attributes:
    vertices: Resting vertices with this identity.
    grid: Lattice of the depth fields.
    depth: Signed depth below the smoothed skin, positive inside.
    bone_depth: Depth minus the local skin-to-bone depth.
    vault: Local skull vault thickness.
    points: Named anatomical positions.
    mandible: Mandible plates.
    mouth: Corrected mouth, or None if the GNM tongue is used as it is.
  """

  vertices: np.ndarray
  grid: voxel_grid.VoxelGrid
  depth: np.ndarray
  bone_depth: np.ndarray
  vault: np.ndarray
  points: Mapping[str, np.ndarray]
  mandible: _Mandible
  mouth: _Mouth | None = None


@dataclasses.dataclass(frozen=True)
class HeadInstance:
  """One identity and expression, ready to be voxelized.

  Attributes:
    vertices: Posed GNM vertices.
    vertices_without_tongue: The same pose with the tongue at rest.
    upright: `vertices_without_tongue` before any joint rotation.
    resting: Identity-dependent anatomy.
    jaw: Motion of the lower teeth, and so of the mandible, in the upright head.
    skull: Motion of the skull caused by the joint rotations.
    neck: Motion of the lower neck caused by the joint rotations.
    pharynx_closure: How far the throat is narrowed, from 0 (open) to 1.
    tongue: Vertices of the closed tongue; see `HeadAnatomy.tongue_triangles`.
      None leaves the tongue out.
    identity: Identity parameters.
    expression: Expression parameters.
    joint_rotations: Axis-angle joint rotations [J, 3] in radians.
  """

  vertices: np.ndarray
  vertices_without_tongue: np.ndarray
  upright: np.ndarray
  resting: _Resting
  jaw: RigidTransform
  skull: RigidTransform
  neck: RigidTransform
  pharynx_closure: float
  tongue: np.ndarray | None
  identity: np.ndarray
  expression: np.ndarray
  joint_rotations: np.ndarray

  @property
  def mandible(self) -> RigidTransform:
    """Motion of the mandible in the world."""
    return self.skull.after(self.jaw)


class HeadAnatomy:
  """Builds labelled tissue volumes from a GNM Head v4 model."""

  def __init__(
      self,
      gnm: gnm_numpy.GNM,
      params: anatomy_params.AnatomyParams | None = None,
  ):
    """Prepares the closed surfaces and landmarks.

    Args:
      gnm: A GNM Head v4 model.
      params: Tissue dimensions.
    """
    self.gnm = gnm
    self.params = params or anatomy_params.AnatomyParams()
    self.template = np.asarray(gnm.template_vertex_positions, np.float64)
    self.triangles = np.asarray(gnm.triangles)
    names = [str(name) for name in gnm.vertex_group_names]
    weights = np.asarray(gnm.vertex_groups)
    if 'mouth_sock' not in names or 'tongue' not in names:
      raise ValueError('The anatomy add-on needs a GNM Head v4 model.')
    self._groups = dict(zip(names, weights > 0.5))
    joints = [str(name) for name in gnm.joint_names]
    self._neck_only = (
        np.asarray(gnm.skinning_weights)[joints.index('neck')] > 0.999)
    self._tongue_components = np.array([
        str(name).startswith('tongue') for name in gnm.expression_names])
    self._build_surfaces()
    self._build_vertex_maps()
    tongue = self._faces(self.group('tongue'))
    self._tongue_topology = tongue_model.TongueTopology.create(tongue)
    if self.params.correct_tongue:
      self.tongue_triangles = self._tongue_topology.triangles
    else:
      self.tongue_triangles = np.unique(
          self.surfaces['tongue'].triangles, return_inverse=True)[1].reshape(
              -1, 3)

  def group(self, name: str) -> np.ndarray:
    """Boolean vertex mask of a GNM vertex group."""
    return self._groups[name]

  def _faces(self, mask: np.ndarray) -> np.ndarray:
    return self.triangles[mask[self.triangles].all(axis=1)]

  def _build_surfaces(self) -> None:
    """Closes each open surface once; only the topology is stored."""
    count = len(self.template)
    close = functools.partial(
        surface_closing.close_surface, num_vertices=count,
        template=self.template)
    skin = self._faces(self.group('skin'))
    in_mouth = self.group('mouth_sock')[skin].all(axis=1)
    in_socket = self.group('eye_sockets')[skin].all(axis=1)
    eyes = self.group('eye_exteriors')
    self.surfaces = {
        'skin': close(skin),
        'mouth_cavity': close(skin[in_mouth], midline_centres=True, flip=True),
        'eye_sockets': close(skin[in_socket], flip=True),
        'outer_skin': close(skin[~in_mouth & ~in_socket]),
        'upper_teeth': close(self._faces(self.group('upper_teeth_and_gums'))),
        'lower_teeth': close(self._faces(self.group('lower_teeth_and_gums'))),
        'tongue': close(self._faces(self.group('tongue'))),
        'eyes': close(self._faces(eyes)),
    }
    self._exterior_skin = skin[~in_mouth]
    self._socket_loops = surface_closing.boundary_loops(skin[in_socket])
    self._mouth_loop = surface_closing.boundary_loops(skin[in_mouth])[0]
    self.tongue_loop, self._upper_loop, self._lower_loop = (
        surface_closing.boundary_loops(self._faces(self.group(name)))[0]
        for name in ('tongue', 'upper_teeth_and_gums', 'lower_teeth_and_gums'))

  def _build_vertex_maps(self) -> None:
    """Per-vertex tissue depths and the smoothing used below soft features."""
    p = self.params
    skin = np.flatnonzero(self.group('skin_exterior'))
    landmark_vertex, depth, position = {}, [], []
    for name, landmark in anatomy_params.DEPTH_LANDMARKS.items():
      sides = (1,) if landmark.position_m[0] == 0 else (1, -1)
      for side in sides:
        point = np.array(landmark.position_m) * [side, 1, 1]
        distance = np.linalg.norm(self.template[skin] - point, axis=1)
        vertex = skin[np.argmin(distance)]
        landmark_vertex[name if side == 1 else f'{name}_right'] = vertex
        depth.append(landmark.depth_mm * _MM)
        position.append(self.template[vertex])
    self._landmark_vertex = landmark_vertex
    # Inverse-distance interpolation of the landmark depths over the surface.
    distance = np.linalg.norm(
        self.template[:, None] - np.array(position)[None], axis=2)
    weight = 1 / (distance + 2e-3) ** 3
    self._depth_map = weight @ np.array(depth) / weight.sum(axis=1)

    x, y, z = np.abs(self.template[:, 0]), self.template[:, 1], (
        self.template[:, 2])
    lateral = _smoothstep(x, 0.035, 0.065) * (1 - _smoothstep(y, 0.32, 0.36))
    front = _smoothstep(z, 0.045, 0.075)
    back = 1 - _smoothstep(z, -0.045, -0.015)
    vault = p.skull_parietal_mm * (1 - front - back)
    vault += p.skull_frontal_mm * front + p.skull_occipital_mm * back
    side = lateral * (1 - back)
    self._vault_map = _MM * (vault * (1 - side) + p.skull_temporal_mm * side)

    ears, lips = self.group('ears'), (
        self.group('upper_lip') | self.group('lower_lip'))
    # The eyelids are taken as the skin within 14 mm of an eye centre in the
    # frontal projection.
    eye = self.template[self.group('left_eye')].mean(axis=0)
    eyelid = (np.hypot(x - eye[0], y - eye[1]) < 0.014) & (z > eye[2])
    scalp = (y > 0.345) | ((z < 0.0) & (y > 0.26))
    skin_mm = np.where(scalp, p.scalp_skin_mm, p.skin_mm)
    self.skin_thickness_m = _MM * np.where(eyelid, p.eyelid_skin_mm, skin_mm)
    fat = np.clip(p.fat_fraction * self._depth_map, p.fat_min_mm * _MM,
                  p.fat_max_mm * _MM)
    nose_tip = self.group('skin') & (
        (self.group('nose_region') & (y < 0.283))
        | ((x < 0.021) & (y > 0.252) & (y < 0.283) & (z > 0.118)))
    self.fat_thickness_m = np.where(ears | lips | eyelid | nose_tip, 0.0, fat)

    # Bone does not follow the ears, lips, eyelids and nose tip. They are
    # replaced by the smooth membrane that spans their outline.
    orbital = self.group('left_orbital_region') | (
        self.group('right_orbital_region'))
    soft = self.group('skin') & (
        ears | lips | orbital | nose_tip | self.group('eye_sockets')
        | self.group('mouth_sock'))
    edges, _ = surface_closing.edge_counts(self._faces(self.group('skin')))
    both = np.concatenate([edges, edges[:, ::-1]])
    adjacency = sparse.csr_matrix(
        (np.ones(len(both)), (both[:, 0], both[:, 1])),
        shape=(len(self.template),) * 2)
    self._soft = np.flatnonzero(soft)
    rows = adjacency[self._soft]
    degree = np.asarray(rows.sum(axis=1)).ravel()
    system = sparse.diags(degree) - rows[:, self._soft]
    self._membrane_solve = sparse_linalg.factorized(system.tocsc())
    self._membrane_edges = rows.multiply(~soft[None]).tocsr()

  def _bone_guide(self, vertices: np.ndarray) -> np.ndarray:
    result = vertices.copy()
    right_side = self._membrane_edges @ vertices
    for axis in range(3):
      result[self._soft, axis] = self._membrane_solve(right_side[:, axis])
    return result

  def _landmark(self, vertices: np.ndarray, name: str) -> np.ndarray:
    """Position of a left-side or mid-plane landmark."""
    return vertices[self._landmark_vertex[name]]

  @functools.lru_cache(maxsize=4)
  def _resting_from_bytes(self, identity: bytes) -> _Resting:
    parameters = np.frombuffer(identity, np.float64)
    resting = self._build_resting(self._pose(parameters, None))
    if self.params.correct_tongue:
      resting = dataclasses.replace(
          resting, mouth=self._build_mouth(resting, parameters))
    return resting

  def _pose(self, identity, expression, rotations=None) -> np.ndarray:
    gnm = self.gnm
    if expression is None:
      expression = np.zeros(gnm.expression_dim)
    return np.asarray(
        gnm(np.asarray(identity, np.float32),
            np.asarray(expression, np.float32),
            np.zeros((gnm.num_joints, 3), np.float32)
            if rotations is None else np.asarray(rotations, np.float32),
            np.zeros(3, np.float32)), np.float64)

  def _build_resting(self, vertices: np.ndarray) -> _Resting:
    """Builds the bone depth fields and named positions of an identity."""
    guide = self._bone_guide(vertices)
    closed = self.surfaces['skin']
    closed_vertices = closed.vertices(guide)
    grid = voxel_grid.VoxelGrid.covering(
        closed_vertices.min(axis=0) - 6e-3, closed_vertices.max(axis=0) + 6e-3,
        _FIELD_SPACING_M)
    inside = voxel_grid.winding_number(
        closed_vertices, closed.triangles, grid) > 0
    skin = closed.triangles[~closed.is_cap]
    samples, owner, weight = voxel_grid.sample_surface(guide, skin, 1.5e-3)
    distance, near = _lattice_distance(samples, inside, grid)
    corners = skin[owner[near]]
    bone = (self._depth_map[corners] * weight[near]).sum(axis=1)
    vault = (self._vault_map[corners] * weight[near]).sum(axis=1)
    depth = np.where(inside.reshape(-1), distance, -distance)

    def field(values):
      return values.astype(np.float32).reshape(grid.shape)

    # The nearest skin point jumps where two parts of the skin are equally far.
    # Smoothing keeps those jumps from tearing the bone surfaces.
    bone, vault = (
        ndimage.gaussian_filter(field(values), 2.5).reshape(-1)
        for values in (bone, vault))

    points = self._named_points(vertices)
    return _Resting(vertices, grid, field(depth), field(depth - bone),
                    field(vault), points,
                    self._build_mandible(vertices, points))

  def _named_points(self, vertices: np.ndarray) -> dict[str, np.ndarray]:
    """Named positions; paired ones are stored for both sides."""
    p = self.params
    points = {name: self._landmark(vertices, name)
              for name in self._landmark_vertex}
    for side, sign in (('left', 1), ('right', -1)):
      points[f'{side}_eye'] = vertices[self.group(f'{side}_eye')].mean(axis=0)
      ear = points['ear' if sign == 1 else 'ear_right']
      inward = np.array([-sign, 1, 1]) * _MM
      # Two segments: a short lateral part and a long part that bends forwards.
      points[f'{side}_canal'] = np.stack([
          ear - 2 * inward * [1, 0, 0],
          ear + inward * [8, 1, -1],
          ear + inward * [p.ear_canal_length_mm - 0.5, -1.5, 3]])
    points['condyles'] = np.stack([
        points[f'ear{suffix}'] + np.array([-sign * 17, 1, 15]) * _MM
        for sign, suffix in ((1, ''), (-1, '_right'))])
    points['ear_mean'] = (points['ear'] + points['ear_right']) / 2
    points['eye_mean'] = (points['left_eye'] + points['right_eye']) / 2
    tongue = vertices[self.group('tongue')]
    points['tongue_low'], points['tongue_high'] = (
        tongue.min(axis=0), tongue.max(axis=0))
    sock = vertices[self.group('mouth_sock')]
    points['mouth_low'], points['mouth_high'] = sock.min(axis=0), sock.max(0)
    points['mid_x'] = np.array([points['eye_mean'][0], 0, 0])
    points['upper_loop'] = vertices[self._upper_loop]
    return points

  def _build_mandible(self, vertices, points) -> _Mandible:
    """Lays out thin plates for the body and the rami of the mandible."""
    p = self.params
    loop = vertices[self._lower_loop]
    centre_x = points['ear_mean'][0]
    body_r, ramus_r = p.mandible_body_half_mm * _MM, (
        p.mandible_ramus_half_mm * _MM)
    plates, radii = [], []
    chin = points['pogonion']
    chin_z = chin[2] - 11 * _MM - body_r
    low_y = points['menton'][1] + 8 * _MM + body_r
    front = loop[:, 2].max()
    for sign in (1, -1):
      suffix = '' if sign == 1 else '_right'
      ear = points[f'ear{suffix}']
      gonion = points[f'gonion{suffix}']
      half = loop[(loop[:, 0] - centre_x) * sign > 0]

      def arch(z, half=half, sign=sign):
        near = half[np.argsort(np.abs(half[:, 2] - z))[:4]]
        outer = near[np.argmax(np.abs(near[:, 0] - centre_x))]
        return outer - np.array([sign * 5 * _MM, 0, 0])

      premolar, molar = arch(front - 0.018), arch(front - 0.042)
      angle = gonion + np.array([-sign * 14, 4, 4]) * _MM
      condyle = points['condyles'][0 if sign == 1 else 1]
      coronoid = ear + np.array([-sign * 18, -3, 40]) * _MM
      notch = ear + np.array([-sign * 17, -13, 27]) * _MM
      middle_top = np.array([centre_x, premolar[1] + 2 * _MM, chin_z])
      middle_low = np.array([centre_x, low_y, chin_z])

      def low(top, y):
        return np.array([top[0], y, top[2]])

      # The lower border rises from the chin to the angle.
      premolar_low = low(premolar, low_y + 1 * _MM)
      molar_low = low(molar, 0.7 * low_y + 0.3 * angle[1])
      front_ramus = np.array([
          0.4 * molar[0] + 0.6 * angle[0], molar[1] - 2 * _MM,
          angle[2] + 0.027])
      front_low = np.array([
          front_ramus[0], 0.35 * low_y + 0.65 * angle[1], front_ramus[2]])
      curve_mid = np.array([
          centre_x + sign * 0.55 * abs(premolar[0] - centre_x), 0,
          0.25 * premolar[2] + 0.75 * chin_z])
      mid_top = curve_mid + [0, middle_top[1], 0]
      mid_low = curve_mid + [0, low_y, 0]
      strip = [(middle_top, middle_low), (mid_top, mid_low),
               (premolar, premolar_low), (molar, molar_low),
               (front_ramus, front_low)]
      for (a, b), (c, d) in zip(strip[:-1], strip[1:]):
        plates += [(a, b, c), (b, d, c)]
        radii += [body_r] * 2
      posterior = angle + (condyle - angle) * 0.5 + [0, 0, 1 * _MM]
      ramus = [(front_ramus, front_low, angle), (front_ramus, angle, posterior),
               (front_ramus, posterior, notch), (front_ramus, notch, coronoid),
               (posterior, condyle, notch)]
      plates += ramus
      radii += [ramus_r] * len(ramus)
      # Condylar head: a short bar across the ramus.
      bar = np.array([4 * _MM, 0, 0])
      plates.append((condyle - bar, condyle + bar, condyle + [0, 0, 1e-4]))
      radii.append(4 * _MM)
    corners = np.array(plates).reshape(-1, 3)
    samples, owner, _ = voxel_grid.sample_surface(
        corners, np.arange(len(corners)).reshape(-1, 3), 0.7e-3)
    return _Mandible(samples, np.array(radii)[owner])

  def instance(
      self,
      identity: np.ndarray | None = None,
      expression: np.ndarray | None = None,
      joint_rotations: np.ndarray | None = None,
      pharynx_closure: float = 0.0,
  ) -> HeadInstance:
    """Poses the model.

    Args:
      identity: Identity parameters; zero if omitted.
      expression: Expression parameters; zero if omitted.
      joint_rotations: Axis-angle rotations [J, 3] in radians; zero if omitted.
        The skull and everything in it turn rigidly with the head joint. This
        is an approximation: the neck has no spine.
      pharynx_closure: Narrows the throat, from 0 (open) to 1 (nearly closed).

    Returns:
      The posed head.
    """
    gnm = self.gnm
    identity = np.zeros(gnm.identity_dim) if identity is None else (
        np.asarray(identity, np.float64))
    expression = np.zeros(gnm.expression_dim) if expression is None else (
        np.asarray(expression, np.float64))
    if not 0 <= pharynx_closure <= 1:
      raise ValueError('`pharynx_closure` must be between 0 and 1.')
    resting = self._resting_from_bytes(identity.tobytes())
    still = np.where(self._tongue_components, 0.0, expression)
    upright = self._pose(identity, still)
    lower = self.group('lower_teeth_and_gums')
    jaw = fit_rigid(resting.vertices[lower], upright[lower])
    if joint_rotations is None or not np.any(joint_rotations):
      joint_rotations = np.zeros((gnm.num_joints, 3))
      still_vertices = upright
      skull = neck = RigidTransform(np.eye(3), np.zeros(3))
    else:
      joint_rotations = np.asarray(joint_rotations, np.float64)
      still_vertices = self._pose(identity, still, joint_rotations)
      skull, neck = (
          fit_rigid(upright[mask], still_vertices[mask])
          for mask in (self.group('upper_teeth_and_gums'), self._neck_only))
    vertices = self._pose(identity, expression, joint_rotations)
    # Only tongue vertices depend on the tongue components. Reusing the others
    # rules out differences from rounding.
    tongue = self.group('tongue')
    vertices[~tongue] = still_vertices[~tongue]
    index = self._tongue_topology.gnm_index
    if resting.mouth is None:
      closed = self._raw_tongue(vertices)
    else:
      closed = skull.apply(resting.mouth.tongue.pose(
          skull.apply_inverse(vertices[index]), jaw))
    return HeadInstance(
        vertices, still_vertices, upright, resting, jaw, skull, neck,
        float(pharynx_closure), closed, identity, expression, joint_rotations)

  def _raw_tongue(self, vertices) -> np.ndarray:
    """GNM tongue with a flat cap."""
    return np.concatenate([
        vertices[self._tongue_topology.gnm_index],
        vertices[self.tongue_loop].mean(axis=0, keepdims=True)])

  def _build_mouth(self, resting: _Resting, identity) -> _Mouth:
    """Corrects the tongue and finds the tissue that fills the space around it.

    Args:
      resting: Resting anatomy without a corrected mouth.
      identity: Identity parameters.
    """
    rest, q = resting.vertices, resting.points
    still = RigidTransform(np.eye(3), np.zeros(3))
    head = HeadInstance(
        rest, rest, rest, resting, still, still, still, 0.0, None, identity,
        np.zeros(self.gnm.expression_dim), np.zeros((self.gnm.num_joints, 3)))
    sock = rest[self.group('mouth_sock')]
    low = np.minimum(sock.min(axis=0), q['tongue_low']) - 4e-3
    low[1] -= 0.02  # Room for the cheeks beside a lowered jaw.
    high = np.maximum(sock.max(axis=0), q['tongue_high']) + 4e-3
    grid = voxel_grid.VoxelGrid.covering(low, high, 1e-3)
    samples = self._skin_samples(head)
    air = self._label_block(head, grid, samples) == Label.ORAL_AIR

    teeth = rest[self.group('teeth')]
    index = self._tongue_topology.gnm_index
    palate = tongue_model.palate_height(
        air, grid, q['tongue_high'][1] - 5e-3, teeth[:, 2].max() - 4e-3)
    end = np.array([
        q['mid_x'][0],
        q['menton'][1] + self.params.root_end_height_mm * _MM,
        q['tongue_low'][2] + 16e-3])
    tongue = tongue_model.fit(
        rest[index], self.template[index], self._tongue_topology, palate, end,
        still, self.params)

    head = dataclasses.replace(head, tongue=tongue.vertices)
    labels = self._label_block(head, grid, samples)
    points = grid.points(np.arange(labels.size))
    is_tongue = labels == Label.TONGUE
    # Air stays in a film above the tongue, around its tip, in a thin layer on
    # the teeth and in front of the dental arch.
    body = tongue.vertices[:len(index)]
    top = is_tongue.shape[1] - 1 - is_tongue[:, ::-1].argmax(axis=1)
    top = np.where(is_tongue.any(axis=1), grid.origin_m[1] + top * 1e-3, -1.0)
    top[top < rest[self.tongue_loop, 1].max() + 5e-3] = -1.0
    above = points[:, 1] - np.broadcast_to(
        top[:, None], grid.shape).reshape(-1)
    film = (above > 0) & (above < tongue.rest_gap(points[:, 2])
                          + self.params.tongue_film_mm * _MM)
    tip = body[body[:, 2] > body[:, 2].max() - 15e-3]
    distance, _ = voxel_grid.nearest_within(
        tip, points, _MM * (self.params.tongue_palate_gap_mm
                            + self.params.tongue_film_mm))
    lowest = tip[:, 1].min() + 6e-3
    near_tip = np.isfinite(distance) & (points[:, 1] > lowest)
    centre = np.array([q['mid_x'][0], teeth[:, 2].min() + 0.012])
    arm = points[:, [0, 2]] - centre
    tooth_arm = teeth[:, [0, 2]] - centre
    angle = np.arctan2(tooth_arm[:, 0], tooth_arm[:, 1])
    order = np.argsort(angle)
    radius = ndimage.uniform_filter1d(
        np.linalg.norm(tooth_arm, axis=1)[order], 61, mode='nearest')
    inside_arch = np.linalg.norm(arm, axis=1) < np.interp(
        np.arctan2(arm[:, 0], arm[:, 1]), angle[order], radius)
    to_teeth, _ = voxel_grid.nearest_within(
        teeth, points, self.params.vestibule_gap_mm * _MM)
    cheek = (points[:, 2] < teeth[:, 2].max()
             - self.params.cheek_contact_start_mm * _MM) & np.isinf(to_teeth)
    fill = (labels == Label.ORAL_AIR) & np.where(
        inside_arch, ~near_tip & ~film, cheek).reshape(grid.shape)
    bite = (rest[self.group('teeth') & self.group('upper_teeth_and_gums'),
                 1].min()
            + rest[self.group('teeth') & self.group('lower_teeth_and_gums'),
                   1].max()) / 2
    # Small enclosed remains are tissue, too.
    remains = (labels == Label.ORAL_AIR) & ~fill
    parts, count = ndimage.label(remains)
    size = np.bincount(parts.reshape(-1), minlength=count + 1)
    fill |= remains & (size[parts] < 100)
    # Both fields reach one voxel into their neighbours, so no gap is left.
    fill = ndimage.binary_dilation(fill, np.ones((3, 3, 3))) & ~(
        remains & ~fill)
    height = points[:, 1].reshape(grid.shape)
    # Beside the teeth the cheeks stretch down when the jaw opens.
    outside_arch = ~inside_arch.reshape(grid.shape)
    beside = (fill & outside_arch).any(axis=1, keepdims=True) & outside_arch
    beside &= ~remains & (height < bite)
    return _Mouth(tongue, grid, (fill & (height < bite + 1e-3)).astype(
        np.float32), ((fill & (height > bite - 1e-3)) | beside
                                ).astype(np.float32))

  def _in_mouth_tissue(self, head, local, which) -> np.ndarray:
    """Whether positions in the upright head are in `floor` or `cheek`."""
    mouth = head.resting.mouth
    if mouth is None:
      return np.zeros(len(local), bool)
    if which == 'floor':
      local = head.jaw.apply_inverse(local)
    grid = mouth.grid
    inside = ((local > grid.origin_m) & (
        local < grid.origin_m + (np.array(grid.shape) - 1) * grid.spacing_m)
              ).all(axis=1)
    result = np.zeros(len(local), bool)
    result[inside] = voxel_grid.interpolate(
        getattr(mouth, which), grid, local[inside]) > 0.5
    return result

  def default_grid(
      self, *instances: HeadInstance, spacing_m: float = 1e-3
  ) -> voxel_grid.VoxelGrid:
    """Grid that covers all the given heads, symmetric about x = 0."""
    points = np.concatenate([i.vertices for i in instances])
    lower, upper = points.min(axis=0) - _MARGIN_M, points.max(0) + _MARGIN_M
    half = max(-lower[0], upper[0])
    lower[0], upper[0] = -half, half
    return voxel_grid.VoxelGrid.covering(lower, upper, spacing_m)

  def voxelize(
      self,
      head: HeadInstance | None = None,
      spacing_m: float = 1e-3,
      crop_m: tuple[Any, Any] | None = None,
      grid: voxel_grid.VoxelGrid | None = None,
  ) -> LabelVolume:
    """Labels every voxel of a head.

    Args:
      head: Posed head; the neutral template if omitted.
      spacing_m: Voxel edge length; ignored if `grid` is given.
      crop_m: Optional (lower, upper) corners in metres. The crop has exactly
        the labels that the full grid has there.
      grid: Explicit grid, for example to share one between two poses.

    Returns:
      The labelled volume.
    """
    head = head or self.instance()
    if grid is None:
      if spacing_m <= 0:
        raise ValueError('`spacing_m` must be positive.')
      if crop_m is None:
        grid = self.default_grid(head, spacing_m=spacing_m)
      else:
        grid = voxel_grid.VoxelGrid.covering(*crop_m, spacing_m)
    elif crop_m is not None:
      raise ValueError('Give either `grid` or `crop_m`.')
    fields = self._skin_samples(head)
    nx, ny, nz = grid.shape
    step = max(1, _MAX_BLOCK_VOXELS // (ny * nz))
    blocks = [
        self._label_block(head, dataclasses.replace(
            grid, start=(grid.start[0] + i, *grid.start[1:]),
            shape=(min(step, nx - i), ny, nz)), fields)
        for i in range(0, nx, step)]
    return LabelVolume(
        np.concatenate(blocks), grid, self.params,
        {'identity': head.identity.tolist(),
         'expression': head.expression.tolist(),
         'joint_rotations': head.joint_rotations.tolist(),
         'pharynx_closure': head.pharynx_closure})

  def _skin_samples(self, head: HeadInstance):
    """Samples of the posed skin with their skin and fat thickness."""
    skin = self._exterior_skin
    samples, owner, weight = voxel_grid.sample_surface(
        head.vertices, skin, _SURFACE_SAMPLE_M)
    corners = skin[owner]
    return (samples, (self.skin_thickness_m[corners] * weight).sum(axis=1),
            (self.fat_thickness_m[corners] * weight).sum(axis=1))

  def _winding(self, name, vertices, grid) -> np.ndarray:
    surface = self.surfaces[name]
    return voxel_grid.winding_number(
        surface.vertices(vertices), surface.triangles, grid)

  def tongue_root_zone(
      self, head: HeadInstance, points: np.ndarray
  ) -> np.ndarray:
    """Soft tissue that a moving tongue may enter or leave.

    It surrounds the back and base of the resting tongue, so it does not depend
    on the tongue components. With a corrected tongue it also holds the root and
    the floor of the mouth beside the tongue.

    Args:
      head: Posed head.
      points: World positions.
    """
    points = head.skull.apply_inverse(points)
    rest = head.upright
    tongue = rest[self.group('tongue')]
    low, high = tongue.min(axis=0), tongue.max(axis=0)
    sock = rest[self.group('mouth_sock')]
    front = low[2] - self.params.pharynx_tongue_gap_mm * _MM
    lower = np.array([low[0] - 4e-3, low[1] - 8e-3, front])
    upper = np.array([high[0] + 4e-3, high[1] + 4e-3, sock[:, 2].min() + 0.012])
    behind = ((points > lower) & (points < upper)).all(axis=1)
    # Below the tongue the zone reaches forward to the front of its base.
    loop = rest[self.tongue_loop]
    under = ((points[:, 1] > lower[1])
             & (points[:, 1] < loop[:, 1].max() + 1e-3)
             & (points[:, 0] > lower[0]) & (points[:, 0] < upper[0])
             & (points[:, 2] > front) & (points[:, 2] < loop[:, 2].max()))
    zone = behind | under
    if head.resting.mouth is not None:
      deep = lower.copy()
      deep[1] = min(head.resting.mouth.tongue.root_centre[1],
                    head.jaw.apply(head.resting.mouth.tongue.root_centre)[1])
      deep[1] -= 4e-3
      zone |= ((points > deep) & (points < [
          upper[0], loop[:, 1].max() + 1e-3, loop[:, 2].max()])).all(axis=1)
      zone |= self._in_mouth_tissue(head, points, 'floor')
      zone |= self._in_mouth_tissue(head, points, 'cheek')
    return zone

  def _column(self, loop, y_m, overlap_m=0.0):
    """Closed column between a boundary loop and a horizontal plane.

    Args:
      loop: Ordered positions of the loop.
      y_m: Height of the plane.
      overlap_m: How far the loop is moved away from the plane.

    Returns:
      Vertices and outward-facing triangles.
    """
    near, far = loop.copy(), loop.copy()
    far[:, 1] = y_m
    near[:, 1] += overlap_m * np.sign(near[:, 1].mean() - y_m)
    n = len(loop)
    i, j = np.arange(n), np.roll(np.arange(n), -1)
    centres = np.stack([near.mean(axis=0), far.mean(axis=0)])
    triangles = np.concatenate([
        np.stack([i, j, i + n], 1), np.stack([j, j + n, i + n], 1),
        np.stack([j, i, np.full(n, 2 * n)], 1),
        np.stack([i + n, j + n, np.full(n, 2 * n + 1)], 1)])
    vertices = np.concatenate([near, far, centres])
    if surface_closing.signed_volume(vertices, triangles) < 0:
      triangles = triangles[:, ::-1]
    return vertices, triangles

  def _label_block(self, head, grid, skin_samples) -> np.ndarray:
    """Applies the label priority to one block of voxels.

    From high to low: ear canal, teeth, eye, skin, skull, mandible, nasal air,
    pharyngeal air, tongue, tongue root, oral air, brain, fat, muscle. Voxels
    outside the skin and the mouth stay background, except teeth and tongue.

    Args:
      head: Posed head.
      grid: Block to label.
      skin_samples: Result of `_skin_samples`.

    Returns:
      Labels with the shape of `grid`.
    """
    p = self.params
    rest = head.vertices_without_tongue
    upright = head.upright
    outline = self._winding('skin', rest, grid) > 0
    sockets = self._winding('eye_sockets', rest, grid) > 0
    mouth = (self._winding('mouth_cavity', rest, grid) > 0) & ~outline
    lips = self.group('upper_lip') | self.group('lower_lip')
    mouth |= self._covered_pocket(
        rest, self._mouth_loop, rest[lips, 2].max(),
        ('skin', 'upper_teeth', 'lower_teeth'), grid) & ~outline
    for loop in self._socket_loops:
      sockets |= self._covered_pocket(
          rest, loop, rest[loop, 2].max() + 4e-3, ('skin', 'eyes'), grid)
    upper_winding = self._winding('upper_teeth', rest, grid)
    lower_winding = self._winding('lower_teeth', rest, grid)
    upper, lower = upper_winding > 0, lower_winding > 0
    if head.tongue is None:
      tongue = np.zeros(grid.shape, bool)
    else:
      tongue = voxel_grid.winding_number(
          head.tongue, self.tongue_triangles, grid) > 0
    eyes = self._winding('eyes', rest, grid) > 0
    index = np.flatnonzero(
        outline | sockets | mouth | upper | lower | tongue | eyes)
    labels = np.zeros(int(np.prod(grid.shape)), np.uint8)
    if index.size == 0:
      return labels.reshape(grid.shape)
    points = grid.points(index)

    def pick(mask):
      return mask.reshape(-1)[index]

    tissue = pick(outline)
    result = np.full(len(index), Label.BACKGROUND, np.uint8)
    # Applied from low to high priority.
    result[tissue | pick(sockets)] = Label.MUSCLE

    samples, skin_m, fat_m = skin_samples
    limit = float((skin_m + fat_m).max()) + _MM
    search = np.flatnonzero(tissue)
    distance, near = voxel_grid.nearest_within(samples, points[search], limit)
    is_skin = np.zeros(len(index), bool)
    is_fat = np.zeros(len(index), bool)
    is_skin[search] = distance < skin_m[near]
    is_fat[search] = distance < skin_m[near] + fat_m[near]
    result[is_fat] = Label.FAT

    # The skull and all it carries are described in the upright head.
    local = head.skull.apply_inverse(points)
    bone = self._bone_masks(head.resting, local)
    result[bone['orbit'] & tissue] = Label.FAT
    result[bone['brain'] & tissue] = Label.BRAIN

    oral = pick(mouth)
    in_isthmus = self._isthmus(head, local) & tissue
    result[oral | in_isthmus] = Label.ORAL_AIR
    zone = self.tongue_root_zone(head, points)
    sock_y = upright[self.group('mouth_sock'), 1]

    def column(loop, *args):
      vertices, triangles = self._column(upright[loop], *args)
      return voxel_grid.winding_number(
          head.skull.apply(vertices), triangles, grid)

    root = column(self.tongue_loop, sock_y.min() - 2e-3, 1e-3) > 0
    result[pick(root) & oral] = Label.MUSCLE
    space = oral | in_isthmus
    floor = space & self._in_mouth_tissue(head, local, 'floor')
    cheek = space & self._in_mouth_tissue(head, local, 'cheek')
    result[floor | cheek] = Label.MUSCLE
    outside = ~tissue & ~pick(sockets)
    # The root lies in muscle and does not replace fat or skin.
    if head.resting.mouth is not None:
      zone &= ~is_fat | space
    in_tongue = pick(tongue) & (space | zone | outside)
    result[in_tongue] = Label.TONGUE

    # Tissue between the gums and the lining of the oral cavity. Adding the
    # winding numbers closes each gum surface with a cup instead of a flat cap.
    for loop, winding, plane, label in (
        (self._upper_loop, upper_winding, sock_y.max() + 2e-3, Label.SKULL),
        (self._lower_loop, lower_winding, sock_y.min() - 2e-3, Label.MUSCLE)):
      result[pick(winding + column(loop, plane) > 0) & oral] = label

    if p.fill_buccal_vestibule:
      result[oral & self._buccal_vestibule(head, local)] = Label.MUSCLE

    pharynx = voxel_grid.winding_number(*self.pharynx_tube(head), grid) > 0
    result[pick(pharynx) & tissue & ~oral] = Label.PHARYNGEAL_AIR
    if p.include_nasal_air:
      result[bone['nasal'] & tissue & ~oral] = Label.NASAL_AIR
    solid = tissue | oral
    mandible = self._mandible_mask(head, local)
    result[mandible & solid] = Label.MANDIBLE
    result[bone['skull'] & solid] = Label.SKULL
    result[is_skin & tissue] = Label.SKIN
    result[pick(eyes)] = Label.EYE
    for name, mask, bone_label in (
        ('upper_teeth_and_gums', upper, Label.SKULL),
        ('lower_teeth_and_gums', lower, Label.MANDIBLE)):
      self._label_teeth(name, rest, points, pick(mask), is_skin, bone_label,
                        result)
    if head.resting.mouth is not None:
      # The lining of the mouth floor does not cut through the root.
      base = local[:, 1] < upright[self.tongue_loop, 1].max() + 1e-3
      result[in_tongue & base & (result == Label.MUSCLE)] = Label.TONGUE
    for side in ('left', 'right'):
      canal, _ = _polyline_distance(
          local, head.resting.points[f'{side}_canal'])
      result[(canal < p.ear_canal_radius_mm * _MM) & tissue] = (
          Label.EAR_CANAL_AIR)
    labels[index] = result
    return labels.reshape(grid.shape)

  def _label_teeth(self, name, vertices, points, mask, is_skin, bone_label,
                   result) -> None:
    """Splits a closed teeth-and-gums part into teeth, gum and jaw bone."""
    p = self.params
    index = np.flatnonzero(mask)
    if index.size == 0:
      return
    faces = self._faces(self.group(name))
    samples, owner, _ = voxel_grid.sample_surface(vertices, faces, 0.4e-3)
    is_tooth = self.group('teeth')[faces].all(axis=1)[owner]
    distance, near = voxel_grid.nearest(samples, points[index])
    tooth = is_tooth[near] & (distance < p.tooth_depth_mm * _MM)
    gum = ~is_tooth[near] & (distance < p.gum_mm * _MM)
    # The floor of the mouth is part of the lower gums but has no bone.
    to_tooth, _ = voxel_grid.nearest(
        samples[is_tooth], points[index], p.alveolar_reach_mm * _MM)
    gum |= ~np.isfinite(to_tooth) & (bone_label == Label.MANDIBLE)
    label = np.where(
        tooth, Label.TEETH, np.where(gum, Label.MUSCLE, bone_label))
    keep = tooth | ~is_skin[index]
    result[index[keep]] = label[keep]

  def _mandible_mask(self, head: HeadInstance, points) -> np.ndarray:
    """Evaluates the resting mandible at points moved back by the jaw motion."""
    p = self.params
    resting = head.resting
    back = head.jaw.apply_inverse(points)
    samples = resting.mandible.samples
    margin = resting.mandible.half_thickness.max()
    box = np.flatnonzero(((back > samples.min(axis=0) - margin)
                          & (back < samples.max(axis=0) + margin)).all(axis=1))
    result = np.zeros(len(points), bool)
    if len(box):
      distance, near = voxel_grid.nearest(samples, back[box], margin)
      depth = voxel_grid.interpolate(resting.depth, resting.grid, back[box])
      result[box] = (distance < resting.mandible.half_thickness[near]) & (
          depth > p.mandible_min_depth_mm * _MM)
    return result

  def _covered_pocket(self, vertices, loop, front_m, covers, grid):
    """Voxels outside the skin that still have tissue in front of them.

    The caps of the mouth and the eye sockets span the inner rim of the lips and
    lids. Small pockets can remain between a cap and the line where the lips
    touch each other or the lids touch the eye.

    Args:
      vertices: Posed vertices.
      loop: Rim of the opening; the search is limited to its bounding box.
      front_m: Front end of the search.
      covers: Names of the surfaces that count as tissue.
      grid: Block to evaluate.

    Returns:
      Mask with the shape of `grid`.
    """
    result = np.zeros(grid.shape, bool)
    lower = vertices[loop].min(axis=0) - 1e-3
    upper = vertices[loop].max(axis=0) + 1e-3
    upper[2] = front_m + 2e-3
    box = voxel_grid.VoxelGrid.covering(lower, upper, grid.spacing_m)
    # The box does not depend on the block, so crops agree with the full grid.
    tissue = np.any(
        [self._winding(name, vertices, box) > 0 for name in covers], axis=0)
    covered = np.logical_or.accumulate(tissue[..., ::-1], axis=2)[..., ::-1]
    pocket = covered & ~tissue
    shift = np.array(box.start) - grid.start
    first = np.maximum(shift, 0)
    last = np.minimum(shift + box.shape, grid.shape)
    if (last > first).all():
      result[tuple(slice(a, b) for a, b in zip(first, last))] = pocket[tuple(
          slice(a, b) for a, b in zip(first - shift, last - shift))]
    return result

  def _buccal_vestibule(self, head: HeadInstance, points) -> np.ndarray:
    """Part of the oral cavity between the cheeks and the dental arches.

    The GNM mouth lining is a wide bag that leaves about a centimetre of air
    beside the teeth, where real cheeks rest against them.

    Args:
      head: Posed head.
      points: Positions in the upright head.
    """
    rest = head.upright
    centre_x = head.resting.points['mid_x'][0]
    gap = self.params.vestibule_gap_mm * _MM
    teeth = rest[self.group('teeth')]
    front = teeth[:, 2].max() - self.params.vestibule_start_mm * _MM
    side = np.abs(points[:, 0] - centre_x)
    levels = np.linspace(teeth[:, 2].min() - 1e-3, front + 6e-3, 16)
    outer = np.array([
        np.abs(teeth[np.argsort(np.abs(teeth[:, 2] - z))[:60], 0]
               - centre_x).max() for z in levels])
    outer = ndimage.gaussian_filter1d(outer, 1.0, mode='nearest')
    return (points[:, 2] < front) & (
        side > np.interp(points[:, 2], levels, outer) + gap)

  def _isthmus(self, head: HeadInstance, points) -> np.ndarray:
    """Passage between the oral cavity and the pharynx."""
    q = head.resting.points
    centre_x = q['mid_x'][0]
    front = q['mouth_low'][2] + 5e-3
    top = q['tongue_high'][1] + 4e-3
    bottom = q['tongue_low'][1] + 5e-3
    y, half = (top + bottom) / 2, (top - bottom) / 2
    radius = np.hypot((points[:, 0] - centre_x) / 14e-3,
                      (points[:, 1] - y) / half)
    return (radius < 1) & (points[:, 2] < front) & (
        points[:, 2] > self._pharynx_nodes(q)[1, 2])

  def _pharynx_nodes(self, q) -> np.ndarray:
    """Centre line of the pharynx and trachea, from top to bottom."""
    p = self.params
    x = q['mid_x'][0]
    z = q['tongue_low'][2] - (
        p.pharynx_tongue_gap_mm + p.pharynx_half_depth_mm) * _MM
    top = q['mouth_high'][1] + 14e-3
    chin, throat, nape = q['menton'][1], q['throat'], q['nape']
    return np.array([
        [x, top, z + 1e-3],
        [x, q['tongue_low'][1] + 6e-3, z],
        [x, chin + 2e-3, z - 3e-3],
        [x, throat[1] - 20e-3, 0.62 * z + 0.05 * nape[2]],
        [x, throat[1] - 0.12, 0.62 * z + 0.05 * nape[2] - 0.01]])

  def pharynx_tube(self, head: HeadInstance) -> tuple[np.ndarray, np.ndarray]:
    """Closed tube of the pharynx and trachea in its posed position.

    Its topology is the same for every pose. In a turned head the tube blends
    from the motion of the lower neck to the motion of the skull.

    Args:
      head: Posed head.

    Returns:
      Vertices and outward-facing triangles.
    """
    p = self.params
    nodes = self._pharynx_nodes(head.resting.points)
    segments = 48
    y = np.linspace(nodes[0, 1], nodes[-1, 1], 90)
    centre = np.stack([np.interp(-y, -nodes[:, 1], nodes[:, k])
                       for k in range(3)], axis=1)
    wide = np.interp(-y, -nodes[:, 1], _MM * np.array(
        [p.pharynx_half_width_mm] * 3 + [p.trachea_radius_mm] * 2))
    deep = np.interp(-y, -nodes[:, 1], _MM * np.array(
        [p.pharynx_half_depth_mm] * 3 + [p.trachea_radius_mm] * 2))
    # The closure acts between the palate and the larynx.
    acts = _smoothstep(y, nodes[2, 1] - 0.015, nodes[2, 1]) * (
        1 - _smoothstep(y, nodes[1, 1] + 0.01, nodes[1, 1] + 0.025))
    scale = 1 - 0.9 * head.pharynx_closure * acts
    angle = 2 * np.pi * (np.arange(segments) + 0.5) / segments
    ring = np.stack([np.cos(angle), np.zeros(segments), np.sin(angle)], axis=1)
    size = np.stack([wide * scale, np.zeros(len(y)), deep * scale], axis=1)
    vertices = centre[:, None] + ring[None] * size[:, None]
    vertices = np.concatenate([vertices.reshape(-1, 3), centre[[0, -1]]])
    chin = head.resting.points['menton'][1]
    weight = _smoothstep(vertices[:, 1], chin - 0.05, chin + 0.04)[:, None]
    vertices = (1 - weight) * head.neck.apply(vertices) + (
        weight * head.skull.apply(vertices))
    i = np.arange(segments)
    j = np.roll(i, -1)
    rows = np.arange(len(y) - 1)[:, None] * segments
    a, b = (rows + i).ravel(), (rows + j).ravel()
    last = (len(y) - 1) * segments
    top = np.full(segments, len(y) * segments)
    triangles = np.concatenate([
        np.stack([a, b, a + segments], 1),
        np.stack([b, b + segments, a + segments], 1),
        np.stack([j, i, top], 1), np.stack([last + i, last + j, top + 1], 1)])
    if surface_closing.signed_volume(vertices, triangles) < 0:
      triangles = triangles[:, ::-1]
    return vertices, triangles

  def _bone_masks(self, resting: _Resting, points) -> dict[str, np.ndarray]:
    """Skull, brain and the cavities next to them, all fixed to the skull."""
    p = self.params
    q = resting.points
    x = points[:, 0] - q['mid_x'][0]
    side = np.abs(x)
    y, z = points[:, 1], points[:, 2]
    beyond = voxel_grid.interpolate(resting.bone_depth, resting.grid, points)
    vault = voxel_grid.interpolate(resting.vault, resting.grid, points)
    ear, eye = q['ear_mean'], q['eye_mean']

    # Floor of the brain: anterior, middle and posterior cranial fossa.
    front_step = _smoothstep(z, ear[2] + 30e-3, ear[2] + 48e-3)
    back_step = 1 - _smoothstep(z, ear[2] - 16e-3, ear[2] - 4e-3)
    front_y = eye[1] + (p.orbit_radius_mm - 2) * _MM + p.skull_base_mm * _MM
    middle_y, back_y = ear[1] + 9e-3, ear[1] - 26e-3
    floor = middle_y + (front_y - middle_y) * front_step
    floor = floor + (back_y - floor) * back_step
    petrous = _smoothstep(z, ear[2] - 14e-3, ear[2] - 8e-3) * (
        1 - _smoothstep(z, ear[2] + 5e-3, ear[2] + 9e-3))
    base = _MM * (p.skull_base_mm
                  + (p.petrous_mm - p.skull_base_mm) * petrous)
    inner = beyond - vault
    brain = (inner > 0) & (y > floor)
    skull = (beyond > 0) & (y > floor - base) & ~brain

    # Face: maxilla and zygoma in front of the palate's rear end.
    loop = q['upper_loop']
    rear = loop[:, 2].min()
    design = np.stack([loop[:, 0], loop[:, 2], np.ones(len(loop))], axis=1)
    plane = np.linalg.lstsq(design, loop[:, 1], rcond=None)[0]
    palate = plane[0] * points[:, 0] + plane[1] * z + plane[2]
    face = (beyond > 0) & (z > rear) & (y > palate) & (y < front_y)
    roof = q['mouth_high'][1] + p.palate_mm * _MM
    face &= (y > roof) | (side > 0.022)
    # Side of the face behind the lateral orbital rim is temporal muscle.
    rim = eye[2] - 14e-3
    face &= ~((z < rim) & (side > np.abs(q['left_eye'][0]) + 9e-3))

    orbit = np.zeros(len(points), bool)
    sinus = np.zeros(len(points), bool)
    half = np.array(p.maxillary_sinus_half_mm) * _MM
    for name, sign in (('left_eye', 1), ('right_eye', -1)):
      relative = points - q[name]
      behind = -relative[:, 2]
      along = np.clip(behind / (p.orbit_depth_mm * _MM), 0, 1)
      axis_x = relative[:, 0] + sign * 0.36 * np.maximum(behind, 0)
      radius = p.orbit_radius_mm * _MM * np.sqrt(1 - along ** 2)
      orbit |= (np.hypot(axis_x, relative[:, 1]) < radius) & (
          behind < p.orbit_depth_mm * _MM)
      centre = np.array([q[name][0], (roof + q[name][1]) / 2 - 4e-3,
                         eye[2] - 16e-3])
      sinus |= (((points - centre) / half) ** 2).sum(axis=1) < 1
    sinus &= (beyond > 3e-3) & ~orbit

    # Zygomatic arch, from the cheek bone to the front of the ear.
    arch = np.zeros(len(points), bool)
    for sign, suffix in ((1, ''), (-1, '_right')):
      zygion = q[f'zygion{suffix}'] - np.array([sign * 10.5e-3, 0, 0])
      cheek = q[f'mid_infraorbital{suffix}'] + np.array(
          [sign * 19e-3, 0, -22e-3])
      root = q[f'ear{suffix}'] + np.array([-sign * 8e-3, 8e-3, 13e-3])
      distance, _ = _polyline_distance(points, np.stack([cheek, zygion, root]))
      arch |= distance < 3.5e-3
    arch &= beyond > -2e-3

    nodes = self._pharynx_nodes(q)
    top = nodes[0, 1]
    # The skull is open above the pharynx whether the throat is open or not.
    centre_z = np.interp(-y, -nodes[:, 1], nodes[:, 2])
    pharynx = (np.hypot(x / (p.pharynx_half_width_mm * _MM),
                        (z - centre_z) / (p.pharynx_half_depth_mm * _MM)) < 1
               ) & (y < top)

    nasal_top = eye[1] - 2e-3
    height = np.clip((y - roof - 2e-3) / (nasal_top - roof - 2e-3), 0, 1)
    width = p.nasal_half_width_mm * _MM * (1 - 0.7 * height)
    nasal = ((y > roof + 2e-3) & (y < nasal_top) & (side < width)
             & (side > 1e-3) & (z > nodes[0, 2]) & (beyond > 1e-3))
    # Behind the bony palate only the lower part stays open.
    nasal &= (z > rear) | (y < top)

    skull |= face | arch
    skull &= ~orbit & ~pharynx
    if p.include_nasal_air:
      skull &= ~(nasal | sinus)
    return {'skull': skull, 'brain': brain, 'orbit': orbit & (beyond > -4e-3),
            'nasal': nasal | sinus}
