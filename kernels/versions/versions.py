import json
import lightgbm
import numpy
import polars
import scipy
import sklearn

with open("/kaggle/working/versions.json", "w") as f:
    json.dump({m.__name__: m.__version__ for m in (lightgbm, numpy, polars, scipy, sklearn)}, f)
