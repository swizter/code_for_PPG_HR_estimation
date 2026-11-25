"""Fixed measurement recipes. Coefficients are validation candidates, not fitted on subjects."""
RECIPES = {
    'line': {'line':1.},
    'beat': {'beat':1.},
    'line_beat': {'line':1.,'beat':.45},
    'line_pulse': {'line':1.,'periodicity':.35},
    'harmonic_beat': {'harmonic':1.,'beat':.45},
    'harmonic_line': {'harmonic':.45,'line':.8},
    'clean': {'clean':1.},
    'clean_line': {'clean':.7,'line':.8},
    'clean_beat': {'clean':.8,'beat':.4},
    'pulse_clean': {'line':.85,'periodicity':.32,'clean':.55},
    'pulse_clean_beat': {'line':.85,'periodicity':.32,'clean':.55,'beat':.2},
    'three_views': {'clean':.60,'line':.70,'beat':.30},
}
def recipe(name):
    return RECIPES.get(name,{name:1.})
def fuse(maps,name):
    return sum(w*maps[k] for k,w in recipe(name).items())

