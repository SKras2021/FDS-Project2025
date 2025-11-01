import json
import pandas as pd
import numpy as np
import pipreqs
import jupyterlab
import notebook
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

with open("train.jsonl", "r") as file:
    data = pd.read_json(file,lines=True)

df = pd.DataFrame(data)

print(df)

"""
#!pipreqs --force
#!python3 -m pip install -r requirements.txt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

with open("train.jsonl", "r") as file:
    data = pd.read_json(file,lines=True)

df = pd.DataFrame(data)
"""