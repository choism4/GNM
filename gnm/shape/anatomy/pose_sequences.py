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


"""Time sequences of poses from amplitude curves."""

from collections.abc import Mapping, Sequence
import types

from gnm.shape.anatomy import controlled_pairs
from gnm.shape.anatomy import head_anatomy
import numpy as np

# Curves besides the motions of `controlled_pairs.PAIR_SPECS`, which are in mm.
# The first three turn the head joint, in degrees: `head_yaw` to the left,
# `head_pitch` downwards and `head_roll` to the right shoulder. The `neck_`
# curves turn the neck joint, which is the root of GNM Head and so moves
# everything. `pharynx_closure` goes from 0 to 1.
_JOINT_CURVES = types.MappingProxyType({
    f'{joint}_{turn}': (joint, axis)
    for joint in ('head', 'neck')
    for axis, turn in enumerate(('pitch', 'yaw', 'roll'))})
CURVE_NAMES = (*controlled_pairs.PAIR_SPECS, *_JOINT_CURVES, 'pharynx_closure')


def pose_sequence(
    anatomy: head_anatomy.HeadAnatomy,
    curves: Mapping[str, Sequence[float]],
    identity: np.ndarray | None = None,
    base_expression: np.ndarray | None = None,
) -> list[head_anatomy.HeadInstance]:
  """Makes one pose per time step.

  Args:
    anatomy: Head anatomy of a GNM Head model.
    curves: Amplitude at each time step for names of `CURVE_NAMES`. All curves
      need the same length. Motions add up.
    identity: Identity parameters; zero if omitted.
    base_expression: Expression at zero amplitude; zero if omitted.

  Returns:
    The poses in time order.
  """
  unknown = set(curves) - set(CURVE_NAMES)
  if unknown:
    raise ValueError(f'Unknown curves: {sorted(unknown)}')
  lengths = {len(values) for values in curves.values()}
  if len(lengths) != 1:
    raise ValueError('Curves are missing or differ in length.')
  gnm = anatomy.gnm
  if base_expression is None:
    base_expression = np.zeros(gnm.expression_dim)
  joints = [str(name) for name in gnm.joint_names]
  poses = []
  for step in range(lengths.pop()):
    expression = np.array(base_expression, np.float64)
    rotations = np.zeros((gnm.num_joints, 3))
    closure = 0.0
    for name, values in curves.items():
      value = float(values[step])
      if name in _JOINT_CURVES:
        joint, axis = _JOINT_CURVES[name]
        rotations[joints.index(joint), axis] = np.radians(value)
      elif name == 'pharynx_closure':
        closure = value
      else:
        expression += controlled_pairs.motion_expression(anatomy, name, value)
    poses.append(anatomy.instance(identity, expression, rotations, closure))
  return poses


def _pulse(time, start, stop) -> np.ndarray:
  """Smooth rise and fall between two times."""
  phase = np.clip((time - start) / (stop - start), 0, 1)
  return np.sin(np.pi * phase) ** 2


def swallow_curves(
    steps: int = 21, size: float = 1.0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """Rough imitation of one swallow.

  The tongue tip rises to the palate, the tongue then moves back, and the throat
  narrows from both sides. Order and times are ASSUMPTIONS, not measured data.
  The skin of the neck, the soft palate, the hyoid bone and the larynx do not
  move, because GNM Head has no such motion.

  Args:
    steps: Number of poses.
    size: Scale of all amplitudes, between 0 and 1.

  Returns:
    Times in seconds and the curves for `pose_sequence`.
  """
  time = np.linspace(0, 1, steps)
  return time, {
      'tongue_up': 6.0 * size * _pulse(time, 0.0, 0.75),
      'tongue_back': 4.0 * size * _pulse(time, 0.2, 0.9),
      'pharynx_closure': 1.0 * size * _pulse(time, 0.35, 0.95)}


def head_turn_curves(
    steps: int = 21, angle_deg: float = 30.0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  """Turns the head to the left, back over the middle to the right, and back.

  Args:
    steps: Number of poses.
    angle_deg: Largest turn to each side.

  Returns:
    Times in seconds and the curves for `pose_sequence`.
  """
  time = np.linspace(0, 2, steps)
  return time, {'head_yaw': angle_deg * np.sin(np.pi * time)}
