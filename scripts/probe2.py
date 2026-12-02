import sys, inspect
sys.path.insert(0, "/content/specdec")
import specdec.drafts as d
print(d.__file__)
print(inspect.getsource(d.NgramDraft.step))
