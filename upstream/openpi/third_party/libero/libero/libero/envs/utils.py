import collections
import numpy as np
import os
import robosuite
import xml.etree.ElementTree as ET
from copy import copy
from robosuite.utils.mjcf_utils import find_elements, xml_path_completion
from robosuite.utils.placement_samplers import ObjectPositionSampler

class MultiRegionRandomSampler(ObjectPositionSampler):

    def __init__(self, name, mujoco_objects=None, x_ranges=[(0, 0)], y_ranges=[(0, 0)], rotation=None, rotation_axis='z', ensure_object_boundary_in_range=True, ensure_valid_placement=True, reference_pos=(0, 0, 0), z_offset=0.0):
        self.x_ranges = x_ranges
        self.y_ranges = y_ranges
        assert len(self.x_ranges) == len(self.y_ranges)
        self.num_ranges = len(self.x_ranges)
        self.idx = 0
        self.rotation = rotation
        self.rotation_axis = rotation_axis
        self.idx = 0
        super().__init__(name=name, mujoco_objects=mujoco_objects, ensure_object_boundary_in_range=ensure_object_boundary_in_range, ensure_valid_placement=ensure_valid_placement, reference_pos=reference_pos, z_offset=z_offset)

    def _sample_x(self, object_horizontal_radius):
        minimum, maximum = self.x_ranges[self.idx]
        if self.ensure_object_boundary_in_range:
            minimum += object_horizontal_radius
            maximum -= object_horizontal_radius
        return np.random.uniform(high=maximum, low=minimum)

    def _sample_y(self, object_horizontal_radius):
        minimum, maximum = self.y_ranges[self.idx]
        if self.ensure_object_boundary_in_range:
            minimum += object_horizontal_radius
            maximum -= object_horizontal_radius
        return np.random.uniform(high=maximum, low=minimum)

    def _sample_quat(self):
        if self.rotation is None:
            rot_angle = np.random.uniform(high=2 * np.pi, low=0)
        elif isinstance(self.rotation, collections.Iterable):
            rot_angle = np.random.uniform(high=max(self.rotation), low=min(self.rotation))
        else:
            rot_angle = self.rotation
        if self.rotation_axis == 'x':
            return np.array([np.cos(rot_angle / 2), np.sin(rot_angle / 2), 0, 0])
        elif self.rotation_axis == 'y':
            return np.array([np.cos(rot_angle / 2), 0, np.sin(rot_angle / 2), 0])
        elif self.rotation_axis == 'z':
            return np.array([np.cos(rot_angle / 2), 0, 0, np.sin(rot_angle / 2)])
        else:
            raise ValueError("Invalid rotation axis specified. Must be 'x', 'y', or 'z'. Got: {}".format(self.rotation_axis))

    def sample(self, fixtures=None, reference=None, on_top=True):
        placed_objects = {} if fixtures is None else copy(fixtures)
        if reference is None:
            base_offset = self.reference_pos
        elif type(reference) is str:
            assert reference in placed_objects, 'Invalid reference received. Current options are: {}, requested: {}'.format(placed_objects.keys(), reference)
            ref_pos, _, ref_obj = placed_objects[reference]
            base_offset = np.array(ref_pos)
            if on_top:
                base_offset += np.array((0, 0, ref_obj.top_offset[-1]))
        else:
            base_offset = np.array(reference)
            assert base_offset.shape[0] == 3, 'Invalid reference received. Should be (x,y,z) 3-tuple, but got: {}'.format(base_offset)
        for obj in self.mujoco_objects:
            assert obj.name not in placed_objects, "Object '{}' has already been sampled!".format(obj.name)
            horizontal_radius = obj.horizontal_radius
            bottom_offset = obj.bottom_offset
            success = False
            for i in range(5000):
                self.idx = np.random.randint(self.num_ranges)
                object_x = self._sample_x(horizontal_radius) + base_offset[0]
                object_y = self._sample_y(horizontal_radius) + base_offset[1]
                object_z = self.z_offset + base_offset[2]
                if on_top:
                    object_z -= bottom_offset[-1]
                location_valid = True
                if self.ensure_valid_placement:
                    for (x, y, z), _, other_obj in placed_objects.values():
                        if np.linalg.norm((object_x - x, object_y - y)) <= other_obj.horizontal_radius + horizontal_radius and object_z - z <= other_obj.top_offset[-1] - bottom_offset[-1]:
                            location_valid = False
                            break
                if location_valid:
                    quat = self._sample_quat()
                    if hasattr(obj, 'init_quat'):
                        quat = quat_multiply(quat, obj.init_quat)
                    pos = (object_x, object_y, object_z)
                    placed_objects[obj.name] = (pos, quat, obj)
                    success = True
                    break
            if not success:
                raise RandomizationError('Cannot place all objects ):')
        return placed_objects

def postprocess_model_xml(xml_str, cameras_dict={}, demo_generation=False):
    path = os.path.split(robosuite.__file__)[0]
    path_split = path.split('/')
    tree = ET.fromstring(xml_str)
    root = tree
    asset = root.find('asset')
    meshes = asset.findall('mesh')
    textures = asset.findall('texture')
    all_elements = meshes + textures
    libero_path = os.getcwd() + '/libero'
    libero_path_split = libero_path.split('/')
    for elem in all_elements:
        old_path = elem.get('file')
        if old_path is None:
            continue
        old_path_split = old_path.split('/')
        if 'robosuite' in old_path_split:
            ind = max((loc for loc, val in enumerate(old_path_split) if val == 'robosuite'))
            new_path_split = path_split + old_path_split[ind + 1:]
            new_path = '/'.join(new_path_split)
            elem.set('file', new_path)
        elif 'libero' in old_path_split and demo_generation:
            ind = max((loc for loc, val in enumerate(old_path_split) if val == 'libero'))
            new_path_split = libero_path_split + old_path_split[ind + 1:]
            new_path = '/'.join(new_path_split)
            elem.set('file', new_path)
        else:
            continue
    cameras = find_elements(root=tree, tags='camera', return_first=False)
    for camera in cameras:
        camera_name = camera.get('name')
        if camera_name in cameras_dict:
            camera.set('name', camera_name)
            camera.set('pos', cameras_dict[camera_name]['pos'])
            camera.set('quat', cameras_dict[camera_name]['quat'])
            camera.set('mode', 'fixed')
    return ET.tostring(root, encoding='utf8').decode('utf8')

def rectangle2xyrange(rect_ranges):
    x_ranges = []
    y_ranges = []
    for rect_range in rect_ranges:
        x_ranges.append([rect_range[0], rect_range[2]])
        y_ranges.append([rect_range[1], rect_range[3]])
    return (x_ranges, y_ranges)
