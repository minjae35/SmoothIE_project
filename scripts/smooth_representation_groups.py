"""Independence graph for verifiably different catalog product types.
One pooled lifestyle/secondary photo cannot itself be used as a training image.
"""
from collections import defaultdict
from smooth_representation_data import Components, family_key

# Mutually distinct product kinds only. Adjacent/convertible furniture is deliberately pooled.
KINDS = {
    **dict.fromkeys('CHAIR SOFA STOOL_SEATING OTTOMAN BENCH BEAN_BAG_CHAIR'.split(),'seat'),
    **dict.fromkeys('LAMP LIGHT_FIXTURE HOME_LIGHTING_AND_LAMPS'.split(),'light'),
    'RUG':'rug','PILLOW':'pillow','WALL_ART':'wall_art','HOME_MIRROR':'mirror',
    **dict.fromkeys('BED HEADBOARD BED_FRAME MATTRESS'.split(),'bed'),
    **dict.fromkeys('TABLE DESK CABINET SHELF DRESSER'.split(),'case_or_table'),
    **dict.fromkeys('VASE PLANTER'.split(),'vessel'),
}

def secondary_links(split,items):
    evidence=defaultdict(set);unsafe=set()
    for g in split:
        for listing in g['listing_ids']:
            if listing not in items:continue
            row=items[listing];typ=g['product_type']
            kind=KINDS.get(typ)
            complete=(kind and row['types']==[typ] and len(row['brands'])==len(row['numbers'])==1)
            for image in row['images']:
                evidence[image].add(kind)
                if not complete or row['main']==image:unsafe.add(image)
    return {i for i,kinds in evidence.items() if i not in unsafe and len(kinds)>1}

def image_key(image,cat,secondary):
    return 'i:'+image+(':'+KINDS[cat] if image in secondary else '')
