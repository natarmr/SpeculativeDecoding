import sys, inspect
sys.path.insert(0, "/content/specdec")
import specdec.decode as d
print("decode.py path:", d.__file__)
print("truncate_cache source:")
print(inspect.getsource(d.truncate_cache))
