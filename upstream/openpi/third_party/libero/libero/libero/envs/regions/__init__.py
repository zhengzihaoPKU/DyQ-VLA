from .base_region_sampler import *
from .workspace_region_sampler import *
from .object_property_sampler import *
REGION_SAMPLERS = {'libero_tabletop_manipulation': {'table': TableRegionSampler}, 'libero_floor_manipulation': {'floor': TableRegionSampler}, 'libero_coffee_table_manipulation': {'coffee_table': TableRegionSampler}, 'libero_living_room_tabletop_manipulation': {'living_room_table': Libero100TableRegionSampler}, 'libero_study_tabletop_manipulation': {'study_table': Libero100TableRegionSampler}, 'libero_kitchen_tabletop_manipulation': {'kitchen_table': Libero100TableRegionSampler}}

def update_region_samplers(problem_name, region_sampler_name, region_sampler_class_name):
    if problem_name not in REGION_SAMPLERS:
        REGION_SAMPLERS[problem_name] = {}
    REGION_SAMPLERS[problem_name][region_sampler_name] = eval(f'{problem_name}.{region_sampler_class_name}')

def get_region_samplers(problem_name, region_sampler_name):
    return REGION_SAMPLERS[problem_name][region_sampler_name]
