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


"""Labels, tissue parameters and landmarks of the GNM Head anatomy add-on.

Every tissue here is a procedural approximation driven by the GNM Head surface.
It is not segmented from medical images. Each default is either taken from a
published source, given next to it, or marked `ASSUMPTION`.

Sources:
  [HS24] Hona and Stephan, "Global facial soft tissue thicknesses for
    craniofacial identification (2023)", Int J Legal Med 138:519-535, 2024.
    doi:10.1007/s00414-023-03087-x. Table 3, total weighted means.
  [CH15] Chopra et al., "A comprehensive examination of topographic thickness
    of skin in the human face", Aesthet Surg J 35(8):1007-1013, 2015.
  [TH19] Thulung et al., "Morphometric Measurement of Cranial Vault Thickness: A
    Tertiary Hospital Based Study", JNMA 57(215):29-32, 2019.
    doi:10.31729/jnma.3949.
  [EC26] Cao et al., "HRCT-Based Three-Dimensional Morphometric Analysis of the
    External Auditory Canal", J Otol 21(4):222-230, 2026.
    doi:10.26599/JOTO.2026.9540077.
"""

import dataclasses
import enum
import types


class Label(enum.IntEnum):
  """Tissue labels stored in the voxel grid."""

  BACKGROUND = 0
  SKIN = 1
  FAT = 2
  MUSCLE = 3
  SKULL = 4
  MANDIBLE = 5
  TEETH = 6
  TONGUE = 7
  ORAL_AIR = 8
  PHARYNGEAL_AIR = 9
  EAR_CANAL_AIR = 10
  BRAIN = 11
  EYE = 12
  NASAL_AIR = 13


LABEL_NAMES = tuple(label.name.lower() for label in Label)


@dataclasses.dataclass(frozen=True)
class AnatomyParams:
  """Dimensions of the procedural tissues, in millimetres.

  Attributes:
    skin_mm: Face and neck skin. [CH15] reports 0.76-1.97 mm of dermis plus
      0.03-0.06 mm of epidermis over the face; 1.5 is inside that range.
    eyelid_skin_mm: Eyelid skin, near the thinnest site of [CH15].
    scalp_skin_mm: Scalp skin. ASSUMPTION.
    fat_fraction: Share of the skin-to-bone depth given to fat. ASSUMPTION.
    fat_min_mm: Lower limit of the subcutaneous fat. ASSUMPTION.
    fat_max_mm: Upper limit of the subcutaneous fat. ASSUMPTION.
    skull_frontal_mm: Frontal vault thickness [TH19].
    skull_parietal_mm: Parietal vault thickness [TH19].
    skull_temporal_mm: Temporal vault thickness [TH19].
    skull_occipital_mm: Occipital vault thickness [TH19].
    skull_base_mm: Thin parts of the skull base. ASSUMPTION.
    petrous_mm: Skull base height around the ear canals. ASSUMPTION.
    gum_mm: Gum thickness over the alveolar bone. ASSUMPTION.
    alveolar_reach_mm: Largest distance of the mandibular alveolar bone from a
      crown. ASSUMPTION.
    tooth_depth_mm: Depth of tooth below the crown surface. ASSUMPTION.
    mandible_body_half_mm: Half thickness of the mandible body. ASSUMPTION.
    mandible_ramus_half_mm: Half thickness of the ramus. ASSUMPTION.
    mandible_min_depth_mm: Least depth of the mandible under the resting skin.
      ASSUMPTION, close to the menton depth of 7.0 in [HS24].
    ear_canal_length_mm: Between the 23.6 and 29.9 means in [EC26] and Grewe et
      al., Am J Audiol 22(1):65-73, 2013.
    ear_canal_radius_mm: Mean radius in [EC26].
    pharynx_half_width_mm: Lateral half axis of the pharynx. ASSUMPTION.
    pharynx_half_depth_mm: Front-back half axis of the pharynx. ASSUMPTION.
    trachea_radius_mm: Radius at the lower end of the neck. ASSUMPTION.
    pharynx_tongue_gap_mm: Gap from resting tongue to pharynx. ASSUMPTION.
    vestibule_gap_mm: Air left between cheeks and side teeth. ASSUMPTION.
    vestibule_start_mm: Distance behind the front teeth from which the cheeks
      touch the teeth. ASSUMPTION.
    fill_buccal_vestibule: Whether the cheeks touch the side teeth. ASSUMPTION.
    palate_mm: Soft tissue between oral cavity and bony palate. ASSUMPTION.
    orbit_radius_mm: Orbit radius at the eye centre. ASSUMPTION.
    orbit_depth_mm: Depth of the orbit behind the eye centre. ASSUMPTION.
    maxillary_sinus_half_mm: Half axes (x, y, z) of each sinus. ASSUMPTION.
    nasal_half_width_mm: Nasal cavity half width at its floor. ASSUMPTION.
    correct_tongue: Whether to raise and widen the resting tongue and to give it
      a root; see `tongue_model`. If False, the GNM tongue is used as it is,
      which leaves far too much air in the closed mouth.
    tongue_palate_gap_mm: Air between resting tongue and palate. ASSUMPTION.
    tongue_tip_gap_mm: The same above the tip of the tongue. ASSUMPTION.
    tongue_contact_gap_mm: Least distance to the palate in any pose. ASSUMPTION.
    tongue_widen_mm: Widening of the tongue body to each side. ASSUMPTION.
    tongue_film_mm: Extra height above the gap to the palate that stays air.
      Higher space beside the raised middle belongs to the gums. ASSUMPTION.
    cheek_contact_start_mm: Distance behind the front teeth from which the
      cheeks rest against the dental arch in a closed mouth. ASSUMPTION.
    tongue_tip_widen_mm: The same near the tip. ASSUMPTION.
    tongue_tip_forward_mm: Shift of the tip towards the front teeth. ASSUMPTION.
    root_end_height_mm: Height of the lower end of the tongue root, near the
      hyoid bone, above the skin under the chin. ASSUMPTION.
    root_end_half_width_mm: Lateral half axis of the lower end. ASSUMPTION.
    root_end_half_depth_mm: Front-back half axis of the lower end. ASSUMPTION.
    root_waist: Width of the root below the tongue relative to the tongue base.
      ASSUMPTION.
    root_jaw_follow: Share of the jaw motion that the lower end of the root
      follows. ASSUMPTION.
    include_nasal_air: Whether to carve the nasal cavity and sinuses.
  """

  skin_mm: float = 1.5
  eyelid_skin_mm: float = 0.8
  scalp_skin_mm: float = 2.0
  fat_fraction: float = 0.35
  fat_min_mm: float = 1.0
  fat_max_mm: float = 6.0
  skull_frontal_mm: float = 8.0
  skull_parietal_mm: float = 7.0
  skull_temporal_mm: float = 4.7
  skull_occipital_mm: float = 8.0
  skull_base_mm: float = 4.0
  petrous_mm: float = 18.0
  gum_mm: float = 1.5
  alveolar_reach_mm: float = 10.0
  tooth_depth_mm: float = 5.0
  mandible_body_half_mm: float = 5.0
  mandible_ramus_half_mm: float = 3.5
  mandible_min_depth_mm: float = 7.0
  ear_canal_length_mm: float = 26.0
  ear_canal_radius_mm: float = 3.29
  pharynx_half_width_mm: float = 12.0
  pharynx_half_depth_mm: float = 6.0
  trachea_radius_mm: float = 8.0
  pharynx_tongue_gap_mm: float = 2.0
  vestibule_gap_mm: float = 1.0
  vestibule_start_mm: float = 16.0
  fill_buccal_vestibule: bool = True
  palate_mm: float = 3.0
  orbit_radius_mm: float = 18.0
  orbit_depth_mm: float = 38.0
  maxillary_sinus_half_mm: tuple[float, float, float] = (12.0, 13.0, 16.0)
  nasal_half_width_mm: float = 9.0
  correct_tongue: bool = True
  tongue_palate_gap_mm: float = 2.0
  tongue_tip_gap_mm: float = 4.0
  tongue_contact_gap_mm: float = 0.2
  tongue_widen_mm: float = 2.0
  tongue_film_mm: float = 0.5
  cheek_contact_start_mm: float = 3.0
  tongue_tip_widen_mm: float = 4.0
  tongue_tip_forward_mm: float = 2.0
  root_end_height_mm: float = 14.0
  root_end_half_width_mm: float = 9.0
  root_end_half_depth_mm: float = 9.0
  root_waist: float = 0.4
  root_jaw_follow: float = 0.5
  include_nasal_air: bool = True


@dataclasses.dataclass(frozen=True)
class DepthLandmark:
  """Skin-to-bone depth at one point of the neutral template (left side).

  Attributes:
    position_m: Approximate skin position on the v4 template; the nearest skin
      vertex is used. Points off the mid plane are mirrored.
    depth_mm: Skin-to-bone depth.
    cited: True if the depth is from [HS24], False if it is an assumption. The
      template positions themselves were picked by eye.
  """

  position_m: tuple[float, float, float]
  depth_mm: float
  cited: bool


DEPTH_LANDMARKS = types.MappingProxyType({
    'opisthocranion': DepthLandmark((0.0, 0.300, -0.070), 6.0, True),
    'vertex': DepthLandmark((0.0, 0.407, 0.020), 5.0, True),
    'glabella': DepthLandmark((0.0, 0.322, 0.125), 5.5, True),
    'nasion': DepthLandmark((0.0, 0.304, 0.122), 6.0, True),
    'rhinion': DepthLandmark((0.0, 0.288, 0.130), 3.0, True),
    'subnasale': DepthLandmark((0.0, 0.255, 0.133), 13.5, True),
    'mid_philtrum': DepthLandmark((0.0, 0.248, 0.132), 11.5, True),
    'mentolabial': DepthLandmark((0.0, 0.214, 0.128), 11.0, True),
    'pogonion': DepthLandmark((0.0, 0.200, 0.129), 11.0, True),
    'gnathion': DepthLandmark((0.0, 0.187, 0.120), 7.5, True),
    'menton': DepthLandmark((0.0, 0.182, 0.100), 7.0, True),
    'mid_supraorbital': DepthLandmark((0.032, 0.327, 0.115), 7.0, True),
    'mid_infraorbital': DepthLandmark((0.032, 0.284, 0.113), 6.5, True),
    'gonion': DepthLandmark((0.060, 0.205, 0.040), 12.5, True),
    'zygion': DepthLandmark((0.073, 0.283, 0.055), 7.5, True),
    'supra_canine': DepthLandmark((0.018, 0.250, 0.125), 10.5, True),
    'infra_canine': DepthLandmark((0.018, 0.212, 0.122), 11.0, True),
    'supra_molar_2': DepthLandmark((0.055, 0.248, 0.090), 26.0, True),
    'infra_molar_2': DepthLandmark((0.052, 0.220, 0.088), 22.0, True),
    'mid_ramus': DepthLandmark((0.066, 0.238, 0.055), 19.5, True),
    'mid_mandible_body': DepthLandmark((0.047, 0.195, 0.080), 11.0, True),
    'lateral_orbit': DepthLandmark((0.054, 0.305, 0.100), 6.0, False),
    'zygoma': DepthLandmark((0.055, 0.282, 0.100), 9.0, False),
    'temple': DepthLandmark((0.073, 0.312, 0.060), 11.0, False),
    'parietal': DepthLandmark((0.075, 0.350, 0.010), 5.5, False),
    'above_ear': DepthLandmark((0.078, 0.315, 0.010), 7.0, False),
    'ear': DepthLandmark((0.069, 0.270, 0.018), 8.0, False),
    'mastoid': DepthLandmark((0.066, 0.258, -0.012), 9.0, False),
    'inion': DepthLandmark((0.0, 0.272, -0.062), 8.0, False),
    'nape': DepthLandmark((0.0, 0.232, -0.042), 45.0, False),
    'lateral_neck': DepthLandmark((0.057, 0.195, 0.010), 45.0, False),
    'throat': DepthLandmark((0.0, 0.165, 0.060), 45.0, False),
})
