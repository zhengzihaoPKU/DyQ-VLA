from xml.etree import ElementTree
from libero.libero.envs.objects import OBJECTS_DICT, get_object_fn
EXCEPTION_DICT = {'flat_stove': 'flat_stove_burner'}

def update_exception_dict(object_name, site_name):
    EXCEPTION_DICT[object_name] = site_name

def get_affordance_regions(objects, verbose=False):
    affordances = {}
    for object_name in objects.keys():
        try:
            obj = get_object_fn(object_name)()
            object_affordance = []
            for site in obj.root.findall('.//site'):
                site_name = site.get('name')
                if 'site' not in site_name and (object_name not in EXCEPTION_DICT or (object_name in EXCEPTION_DICT and site_name not in EXCEPTION_DICT[object_name])):
                    object_affordance.append(site_name.replace(f'{object_name}_', ''))
            if len(object_affordance) > 0:
                affordances[object_name] = object_affordance
        except:
            if verbose:
                print(f'Skipping {object_name}')
    return affordances
