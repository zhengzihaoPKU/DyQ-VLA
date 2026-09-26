import collections
import numpy as np
import os
import robosuite
import xml.etree.ElementTree as ET
from copy import copy
from robosuite.utils.errors import RandomizationError
from robosuite.utils.placement_samplers import ObjectPositionSampler
from robosuite.utils.transform_utils import quat_multiply
import robosuite.utils.transform_utils as T

class MultiRegionRandomSampler(ObjectPositionSampler):

    def __init__(self, name, mujoco_objects=None, x_ranges=[(0, 0)], y_ranges=[(0, 0)], rotation=None, rotation_axis='z', ensure_object_boundary_in_range=True, ensure_valid_placement=True, reference_pos=(0, 0, 0), z_offset=0.0):
        self.x_ranges = x_ranges
        self.y_ranges = y_ranges
        assert len(self.x_ranges) == len(self.y_ranges)
        self.num_ranges = len(self.x_ranges)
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
        elif isinstance(self.rotation, collections.abc.Iterable):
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
            ref_pos, ref_quat, ref_obj = placed_objects[reference]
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

class SiteRegionRandomSampler(ObjectPositionSampler):

    def __init__(self, name, mujoco_objects=None, x_ranges=[(0, 0)], y_ranges=[(0, 0)], rotation=None, rotation_axis='z', ensure_object_boundary_in_range=True, ensure_valid_placement=True, reference_pos=(0, 0, 0), z_offset=0.0, sim=None):
        self.x_ranges = x_ranges
        self.y_ranges = y_ranges
        assert len(self.x_ranges) == len(self.y_ranges)
        self.num_ranges = len(self.x_ranges)
        self.rotation = rotation
        self.rotation_axis = rotation_axis
        self.idx = 0
        self.sim = sim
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
        elif isinstance(self.rotation, tuple) or isinstance(self.rotation, list):
            rot_angle = np.random.uniform(high=max(self.rotation), low=min(self.rotation))
        elif isinstance(self.rotation, dict):
            quat = np.array([0.0, 0.0, 0.0, 1.0])
            for i in range(len(self.rotation.keys())):
                rotation_axis = list(self.rotation.keys())[i]
                rot_angle = np.random.uniform(high=max(self.rotation[rotation_axis]), low=min(self.rotation[rotation_axis]))
                if rotation_axis == 'x':
                    current_quat = np.array([np.sin(rot_angle / 2), 0, 0, np.cos(rot_angle / 2)])
                elif rotation_axis == 'y':
                    current_quat = np.array([0, np.sin(rot_angle / 2), 0, np.cos(rot_angle / 2)])
                elif rotation_axis == 'z':
                    current_quat = np.array([0, 0, np.sin(rot_angle / 2), np.cos(rot_angle / 2)])
                quat = quat_multiply(current_quat, quat)
            return quat
        else:
            rot_angle = self.rotation
        if self.rotation_axis == 'x':
            return np.array([np.sin(rot_angle / 2), 0, 0, np.cos(rot_angle / 2)])
        elif self.rotation_axis == 'y':
            return np.array([0, np.sin(rot_angle / 2), 0, np.cos(rot_angle / 2)])
        elif self.rotation_axis == 'z':
            return np.array([0, 0, np.sin(rot_angle / 2), np.cos(rot_angle / 2)])
        else:
            raise ValueError("Invalid rotation axis specified. Must be 'x', 'y', or 'z'. Got: {}".format(self.rotation_axis))

    def sample(self, sim, fixtures=None, reference=None, site_name='', on_top=True):
        placed_objects = {} if fixtures is None else copy(fixtures)
        if reference is None:
            base_offset = self.reference_pos
        elif type(reference) is str:
            assert reference in placed_objects, 'Invalid reference received. Current options are: {}, requested: {}'.format(placed_objects.keys(), reference)
            ref_pos, ref_quat, ref_obj = placed_objects[reference]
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
            site_x, site_y, site_z = T.quat2mat(T.convert_quat(ref_quat, to='xyzw')) @ sim.data.get_site_xpos(site_name)
            for i in range(5000):
                self.idx = np.random.randint(self.num_ranges)
                object_x = self._sample_x(horizontal_radius) + base_offset[0] + site_x
                object_y = self._sample_y(horizontal_radius) + base_offset[1] + site_y
                object_z = self.z_offset + base_offset[2] + site_z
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

class InSiteRegionRandomSampler(SiteRegionRandomSampler):

    def __init__(self, name, mujoco_objects=None, x_ranges=[(0, 0)], y_ranges=[(0, 0)], rotation=None, rotation_axis='z', ensure_object_boundary_in_range=True, ensure_valid_placement=True, reference_pos=(0, 0, 0), z_offset=0.0):
        super().__init__(name=name, mujoco_objects=mujoco_objects, ensure_object_boundary_in_range=ensure_object_boundary_in_range, x_ranges=x_ranges, y_ranges=y_ranges, rotation=rotation, rotation_axis=rotation_axis, ensure_valid_placement=ensure_valid_placement, reference_pos=reference_pos, z_offset=z_offset)

    def _sample_quat(self):
        if self.rotation is None:
            rot_angle = np.random.uniform(high=2 * np.pi, low=0)
        elif isinstance(self.rotation, tuple) or isinstance(self.rotation, list):
            rot_angle = np.random.uniform(high=max(self.rotation), low=min(self.rotation))
        elif isinstance(self.rotation, dict):
            quat = np.array([0.0, 0.0, 0.0, 1.0])
            for i in range(len(self.rotation.keys())):
                rotation_axis = list(self.rotation.keys())[i]
                rot_angle = np.random.uniform(high=max(self.rotation[rotation_axis]), low=min(self.rotation[rotation_axis]))
                if rotation_axis == 'x':
                    current_quat = np.array([np.sin(rot_angle / 2), 0, 0, np.cos(rot_angle / 2)])
                elif rotation_axis == 'y':
                    current_quat = np.array([0, np.sin(rot_angle / 2), 0, np.cos(rot_angle / 2)])
                elif rotation_axis == 'z':
                    current_quat = np.array([0, 0, np.sin(rot_angle / 2), np.cos(rot_angle / 2)])
                quat = quat_multiply(current_quat, quat)
            return quat
        else:
            rot_angle = self.rotation
        if self.rotation_axis == 'x':
            return np.array([np.sin(rot_angle / 2), 0, 0, np.cos(rot_angle / 2)])
        elif self.rotation_axis == 'y':
            return np.array([0, np.sin(rot_angle / 2), 0, np.cos(rot_angle / 2)])
        elif self.rotation_axis == 'z':
            return np.array([0, 0, np.sin(rot_angle / 2), np.cos(rot_angle / 2)])
        else:
            raise ValueError("Invalid rotation axis specified. Must be 'x', 'y', or 'z'. Got: {}".format(self.rotation_axis))

    def sample(self, sim, fixtures=None, reference=None, site_name='', on_top=True):
        placed_objects = {} if fixtures is None else copy(fixtures)
        if reference is None:
            base_offset = self.reference_pos
        elif type(reference) is str:
            assert reference in placed_objects, 'Invalid reference received. Current options are: {}, requested: {}'.format(placed_objects.keys(), reference)
            ref_pos, ref_quat, ref_obj = placed_objects[reference]
            base_offset = np.array(ref_pos)
        else:
            base_offset = np.array(reference)
            assert base_offset.shape[0] == 3, 'Invalid reference received. Should be (x,y,z) 3-tuple, but got: {}'.format(base_offset)
        for obj in self.mujoco_objects:
            assert obj.name not in placed_objects, "Object '{}' has already been sampled!".format(obj.name)
            horizontal_radius = obj.horizontal_radius
            bottom_offset = obj.bottom_offset
            success = False
            site_x, site_y, site_z = T.quat2mat(T.convert_quat(ref_quat, to='xyzw')) @ sim.data.get_site_xpos(site_name)
            for i in range(5000):
                self.idx = np.random.randint(self.num_ranges)
                object_x = self._sample_x(0) + base_offset[0] + site_x
                object_y = self._sample_y(0) + base_offset[1] + site_y
                object_z = self.z_offset + base_offset[2] + site_z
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
                import pdb
                pdb.set_trace()
                raise RandomizationError('Cannot place all objects ):')
        return placed_objects

class SiteSequentialCompositeSampler(ObjectPositionSampler):

    def __init__(self, name):
        self.samplers = collections.OrderedDict()
        self.sample_args = collections.OrderedDict()
        super().__init__(name=name)

    def append_sampler(self, sampler, sample_args=None):
        for obj in sampler.mujoco_objects:
            assert obj not in self.mujoco_objects, f"Object '{obj.name}' already has sampler associated with it!"
            self.mujoco_objects.append(obj)
        self.samplers[sampler.name] = sampler
        self.sample_args[sampler.name] = sample_args

    def hide(self, mujoco_objects):
        sampler = UniformRandomSampler(name='HideSampler', mujoco_objects=mujoco_objects, x_range=[-10, -20], y_range=[-10, -20], rotation=[0, 0], rotation_axis='z', z_offset=10, ensure_object_boundary_in_range=False, ensure_valid_placement=False)
        self.append_sampler(sampler=sampler)

    def add_objects(self, mujoco_objects):
        raise AttributeError('add_objects() should not be called for SequentialCompsiteSamplers!')

    def add_objects_to_sampler(self, sampler_name, mujoco_objects):
        mujoco_objects = [mujoco_objects] if isinstance(mujoco_objects, MujocoObject) else mujoco_objects
        for obj in mujoco_objects:
            assert obj not in self.mujoco_objects, f"Object '{obj.name}' already has sampler associated with it!"
            self.mujoco_objects.append(obj)
        assert sampler_name in self.samplers.keys(), 'Invalid sub-sampler specified, valid options are: {}, requested: {}'.format(self.samplers.keys(), sampler_name)
        self.samplers[sampler_name].add_objects(mujoco_objects)

    def reset(self):
        super().reset()
        for sampler in self.samplers.values():
            sampler.reset()

    def sample(self, sim, fixtures=None, reference=None, on_top=True):
        placed_objects = {} if fixtures is None else copy(fixtures)
        for sampler, s_args in zip(self.samplers.values(), self.sample_args.values()):
            if s_args is None:
                s_args = {}
            for arg_name, arg in zip(('reference', 'on_top'), (reference, on_top)):
                if arg_name not in s_args:
                    s_args[arg_name] = arg
            new_placements = sampler.sample(sim=sim, fixtures=placed_objects, **s_args)
            placed_objects.update(new_placements)
        return placed_objects
