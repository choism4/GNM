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


"""Controlled pose pairs: jaw only, lips only and tongue only.

Each pair starts from the same identity and base expression. The changed pose is
the most probable one under the GNM expression prior (a unit normal over the
coefficients) that moves a chosen set of vertices by the requested amount.
"""

from collections.abc import Mapping
import dataclasses
import functools
import types

from gnm.shape.anatomy import head_anatomy
import numpy as np

# Vertex groups used to summarize the motion of the outer skin.
SKIN_REGIONS = types.MappingProxyType({
    'lips': ('upper_lip', 'lower_lip'),
    'chin': ('chin_region',),
    'cheek': ('left_cheek_region', 'right_cheek_region'),
    'zygomatic': ('left_zygomatic_region', 'right_zygomatic_region'),
    'parotid': ('left_parotid_region', 'right_parotid_region'),
    'ears': ('ears',),
})


@dataclasses.dataclass(frozen=True)
class PairSpec:
  """One controlled motion.

  Attributes:
    moves: Which part moves: 'jaw', 'lips' or 'tongue'.
    amount_mm: Requested displacement of the driven vertices.
    direction: Unit direction for the tongue; lip motion name for the lips. For
      'part' the amount is the widening of the lip gap in the middle.
  """

  moves: str
  amount_mm: float
  direction: tuple[float, float, float] | str | None = None


PAIR_SPECS = types.MappingProxyType({
    'jaw_open': PairSpec('jaw', 10.0),
    'lips_part': PairSpec('lips', 3.0, 'part'),
    'lips_protrude': PairSpec('lips', 3.0, 'protrude'),
    'tongue_up': PairSpec('tongue', 5.0, (0.0, 1.0, 0.0)),
    'tongue_forward': PairSpec('tongue', 5.0, (0.0, 0.0, 1.0)),
    'tongue_back': PairSpec('tongue', 5.0, (0.0, 0.0, -1.0)),
    'tongue_left': PairSpec('tongue', 5.0, (1.0, 0.0, 0.0)),
    'tongue_right': PairSpec('tongue', 5.0, (-1.0, 0.0, 0.0)),
})


@dataclasses.dataclass(frozen=True)
class OuterSkin:
  """Closed outer skin with the same triangles for every pose.

  The mouth opening, the eyelid openings and the neck are closed with flat fans.
  The linings of the mouth and the eye sockets are not part of it.

  Attributes:
    triangles: Triangles [T, 3], facing outwards.
    gnm_index: GNM vertex of each mesh vertex, or -1 for a cap centre.
    is_cap: Mask of the triangles that close an opening.
  """

  triangles: np.ndarray
  gnm_index: np.ndarray
  is_cap: np.ndarray
  _anatomy: head_anatomy.HeadAnatomy
  _used: np.ndarray

  def vertices(self, head: head_anatomy.HeadInstance) -> np.ndarray:
    """Vertices of a posed head in metres."""
    surface = self._anatomy.surfaces['outer_skin']
    return self.select(surface.vertices(head.vertices))

  def select(self, vertices: np.ndarray) -> np.ndarray:
    """Keeps the mesh vertices of a capped GNM vertex array."""
    return vertices[self._used]


def outer_skin(anatomy: head_anatomy.HeadAnatomy) -> OuterSkin:
  """Extracts the closed outer skin topology."""
  surface = anatomy.surfaces['outer_skin']
  used, triangles = np.unique(surface.triangles, return_inverse=True)
  gnm_index = np.where(used < len(anatomy.template), used, -1)
  return OuterSkin(triangles.reshape(-1, 3), gnm_index, surface.is_cap, anatomy,
                   used)


def _solve(basis, target, sigma) -> np.ndarray:
  """Most probable coefficients for noisy displacement targets.

  Args:
    basis: Displacement per coefficient [C, R] in millimetres.
    target: Wanted displacements [R] in millimetres.
    sigma: Tolerance of each target [R] in millimetres.
  """
  a = (basis / sigma).T
  return np.linalg.solve(a.T @ a + np.eye(len(basis)), a.T @ (target / sigma))


def _tongue_tip(anatomy: head_anatomy.HeadAnatomy) -> np.ndarray:
  """Vertices of the free tip on the resting template tongue."""
  tongue = np.flatnonzero(anatomy.group('tongue'))
  points = anatomy.template[tongue]
  base_top = anatomy.template[anatomy.tongue_loop, 1].max()
  free = tongue[points[:, 1] > base_top + 2e-3]
  z = anatomy.template[free, 2]
  return free[z > z.max() - 10e-3]


def _incisors(anatomy: head_anatomy.HeadAnatomy) -> np.ndarray:
  """Vertices of the lower front teeth."""
  lower = np.flatnonzero(
      anatomy.group('lower_teeth_and_gums') & anatomy.group('teeth'))
  points = anatomy.template[lower]
  return lower[(np.abs(points[:, 0]) < 6e-3) & (points[:, 2] > 0.115)]


def _joint_motion(anatomy, basis, lower_teeth) -> np.ndarray:
  """Linearized motion of the jaw joints per expression coefficient.

  Args:
    anatomy: Head anatomy of a GNM Head model.
    basis: Displacements [C, V, 3] of the lower teeth in millimetres.
    lower_teeth: Vertex indices of the lower teeth.

  Returns:
    Mean displacement [C, 3] of the two condyles if they follow the teeth.
  """
  condyles = anatomy.instance().resting.points['condyles']
  points = anatomy.template[lower_teeth]
  arm = points - points.mean(axis=0)
  # Small rigid motion: d = t + w x r.
  zero = np.zeros(len(arm))
  x, y, z = arm.T
  cross = np.stack([np.stack([zero, z, -y], 1), np.stack([-z, zero, x], 1),
                    np.stack([y, -x, zero], 1)], axis=1)
  design = np.concatenate(
      [np.tile(np.eye(3), (len(arm), 1, 1)), cross], axis=2).reshape(-1, 6)
  motion = np.linalg.lstsq(design, basis.reshape(len(basis), -1).T,
                           rcond=None)[0]
  joint_arm = condyles.mean(axis=0) - points.mean(axis=0)
  return motion[:3].T + np.cross(motion[3:].T, joint_arm)


def solve_expression(
    anatomy: head_anatomy.HeadAnatomy, spec: PairSpec
) -> np.ndarray:
  """Finds the expression change that produces a controlled motion.

  Args:
    anatomy: Head anatomy of a GNM Head model.
    spec: Requested motion.

  Returns:
    Expression parameters, zero outside the driven group of components.
  """
  gnm = anatomy.gnm
  names = np.array([str(name) for name in gnm.expression_names])
  basis = np.asarray(gnm.expression_basis, np.float64) * 1e3
  lower_teeth = np.flatnonzero(anatomy.group('lower_teeth_and_gums'))
  if spec.moves == 'tongue':
    component = np.char.startswith(names, 'tongue')
    vertices = _tongue_tip(anatomy)
    target = np.tile(np.array(spec.direction) * spec.amount_mm,
                     (len(vertices), 1))
    sigma = np.full(target.shape, 0.5)
  elif spec.moves == 'jaw':
    # Prescribed are the mean drop and side shift of the incisors, and that the
    # jaw joints do not rise. The expression statistics alone would push the
    # joints several millimetres up into the skull. Protrusion and the skin
    # follow from the statistics.
    component = np.char.startswith(names, 'lower_face')
    mean = basis[component][:, _incisors(anatomy)].mean(axis=1)
    joint = _joint_motion(anatomy, basis[component][:, lower_teeth],
                          lower_teeth)
    result = np.zeros(gnm.expression_dim)
    result[component] = _solve(
        np.concatenate([mean[:, :2], joint[:, 1:2]], axis=1),
        np.array([0.0, -spec.amount_mm, 0.0]), np.array([0.01, 0.01, 0.2]))
    return result
  elif spec.moves == 'lips':
    component = np.char.startswith(names, 'lower_face')
    upper = np.flatnonzero(anatomy.group('upper_lip'))
    lower = np.flatnonzero(anatomy.group('lower_lip'))
    vertices = np.concatenate([upper, lower, lower_teeth])
    target = np.zeros((len(vertices), 3))
    lips = len(upper) + len(lower)
    if spec.direction == 'protrude':
      target[:lips, 2] = spec.amount_mm
    elif spec.direction == 'part':
      # Zero at the corners of the mouth, largest at the middle.
      x = anatomy.template[vertices[:lips], 0]
      shape = 1 - (x / np.abs(x).max()) ** 2
      sign = np.where(np.arange(lips) < len(upper), 0.5, -0.5)
      target[:lips, 1] = spec.amount_mm * shape * sign
    else:
      raise ValueError(f'Unknown lip motion: {spec.direction}')
    sigma = np.full(target.shape, 0.01)
    sigma[:lips] = 1.0
  else:
    raise ValueError(f'Unknown moving part: {spec.moves}')
  result = np.zeros(gnm.expression_dim)
  selected = basis[component][:, vertices].reshape(component.sum(), -1)
  target = target.reshape(-1)
  solution = _solve(selected, target, sigma.reshape(-1))
  # The prior holds the motion back. Rescaling restores the requested amount
  # along the target; the jaw stays still in proportion.
  solution *= (target @ target) / (solution @ selected @ target)
  result[component] = solution
  return result


def motion_expression(
    anatomy: head_anatomy.HeadAnatomy, name: str, amount_mm: float
) -> np.ndarray:
  """Expression for one of `PAIR_SPECS` at any amplitude.

  The expression is proportional to the amplitude, so arbitrarily small motions
  are possible.

  Args:
    anatomy: Head anatomy of a GNM Head model.
    name: Key of `PAIR_SPECS`.
    amount_mm: Displacement of the driven vertices.
  """
  spec = PAIR_SPECS[name]
  unit = dataclasses.replace(spec, amount_mm=1.0)
  return amount_mm * _unit_expression(anatomy, unit)


@functools.lru_cache(maxsize=32)
def _unit_expression(anatomy, spec) -> np.ndarray:
  return solve_expression(anatomy, spec)


def _summary(displacement_mm: np.ndarray) -> dict[str, float]:
  size = np.linalg.norm(displacement_mm, axis=1)
  return {'mean_mm': float(size.mean()),
          'rms_mm': float(np.sqrt((size**2).mean())),
          'max_mm': float(size.max())}


def displacement_report(
    anatomy: head_anatomy.HeadAnatomy,
    base: head_anatomy.HeadInstance,
    moved: head_anatomy.HeadInstance,
) -> dict[str, Mapping[str, object]]:
  """Measures how far each part moved between two poses.

  Args:
    anatomy: Head anatomy that made both instances.
    base: Reference pose.
    moved: Changed pose.

  Returns:
    Displacements in millimetres of the inner parts and the skin regions, plus
    the rigid jaw motion.
  """
  delta = (moved.vertices - base.vertices) * 1e3
  # The corrected tongue keeps the GNM vertices, but not their exact motion.
  tongue = np.flatnonzero(anatomy.group('tongue'))
  delta[tongue] = (moved.tongue - base.tongue)[:len(tongue)] * 1e3
  tip = _tongue_tip(anatomy)
  incisors = _incisors(anatomy)
  inner = {
      'tongue': _summary(delta[anatomy.group('tongue')]),
      'tongue_tip': _summary(delta[tip]) | {
          'vector_mm': delta[tip].mean(axis=0).tolist()},
      'lower_teeth': _summary(delta[anatomy.group('lower_teeth_and_gums')]),
      'lower_incisors': _summary(delta[incisors]) | {
          'vector_mm': delta[incisors].mean(axis=0).tolist()},
      'upper_teeth': _summary(delta[anatomy.group('upper_teeth_and_gums')]),
  }
  regions = {
      name: _summary(delta[np.any([anatomy.group(g) for g in groups], axis=0)])
      for name, groups in SKIN_REGIONS.items()}
  regions['all_outer_skin'] = _summary(delta[anatomy.group('skin_exterior')])
  rotation = moved.jaw.rotation @ base.jaw.rotation.T
  cosine = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
  joints = base.resting.points['condyles']
  condyle = moved.jaw.apply(joints) - base.jaw.apply(joints)
  condyle = 1e3 * condyle.mean(axis=0)
  jaw = {'rotation_deg': float(np.degrees(np.arccos(cosine))),
         'condyle_vector_mm': condyle.tolist(),
         'rigid_residual_max_mm': moved.jaw.max_residual_m * 1e3}
  return {'inner': inner, 'outer_skin': regions, 'jaw': jaw}
