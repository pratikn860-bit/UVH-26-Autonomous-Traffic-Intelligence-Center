import os
import pytest
from tracking.road_metrics import PCE_MAPPING, get_pce, MissingCategoryError

def test_pce_mapping_coverage():
    """
    Asserts that every class ID from 0 to N-1 (where N is the number of 
    traffic classes in uvh_classes.txt) has a valid mapping in PCE_MAPPING.
    """
    classes_file = os.path.join(os.path.dirname(__file__), '..', 'uvh_classes.txt')
    
    assert os.path.exists(classes_file), "uvh_classes.txt not found!"
    
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]
        
    num_classes = len(classes)
    
    # Assert that no classes are missing
    for category_id in range(num_classes):
        try:
            pce = get_pce(category_id)
            assert isinstance(pce, float), f"PCE weight for {classes[category_id]} must be a float"
        except MissingCategoryError:
            pytest.fail(f"Missing PCE mapping for class {category_id} ({classes[category_id]}). "
                        f"PCE_MAPPING must be 0-indexed and cover all classes.")
                        
    # Ensure there are no extra unmapped classes throwing off the logic
    # The max key should be num_classes - 1
    assert max(PCE_MAPPING.keys()) == num_classes - 1, \
        f"PCE_MAPPING has keys outside the expected range (max expected: {num_classes - 1})"
