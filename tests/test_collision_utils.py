"""Unit tests for src/collision_utils.py """


from collision_helpers import clean_intersection
 
 
def test_street_order_does_not_matter():
    a = clean_intersection("Telegraph Ave & Ashby Ave")
    b = clean_intersection("Ashby Ave & Telegraph Ave")
    assert a == b
 
 
def test_different_separators_and_case():
    assert clean_intersection("ashby ave / telegraph ave") == "ASHBY AVE & TELEGRAPH AVE"
    assert clean_intersection("Ashby Ave and Telegraph Ave") == "ASHBY AVE & TELEGRAPH AVE"
 
 
def test_single_street_is_left_alone():
    assert clean_intersection("University Ave") == "UNIVERSITY AVE"