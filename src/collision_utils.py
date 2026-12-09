"""Helper functions for collision dataset
"""

def clean_intersection(name):
    """Standardize an intersection name so the street order doesn't matter.
 
    Example: "Telegraph Ave & Ashby Ave" and "ashby ave / telegraph ave"
    both become "ASHBY AVE & TELEGRAPH AVE".
    """
    text = str(name).upper().strip()
    text = text.replace(" AND ", " & ").replace("/", " & ")
    streets = [s.strip() for s in text.split("&") if s.strip()]
    if len(streets) != 2:
        return text
    streets.sort()
    return " & ".join(streets)