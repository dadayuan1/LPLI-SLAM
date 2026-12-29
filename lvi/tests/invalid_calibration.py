"""The standalone solver must reject malformed transforms before reading state files."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

identity = [[int(i == j) for j in range(4)] for i in range(4)]
for case in ('rows','columns','reflection','last_row','nonfinite'):
    T = [r.copy() for r in identity]
    if case=='rows':
        T.append(T[0])
    elif case=='columns':
        T[0].append(0)
    elif case=='reflection':
        T[0][0] = -1
    elif case=='last_row':
        T[3][0] = 1
    else:
        T[1][3] = 'nan'
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root/'calibration.json').write_text(json.dumps({'T_BC':T}))
        result = subprocess.run([sys.argv[1],'--data',directory,'--out',str(root/'out'),
                                 '--mode','point-lines'],capture_output=True,text=True,timeout=10)
        message = result.stdout + result.stderr
        if result.returncode<=0 or ('T_BC' not in message and not (case=='nonfinite' and 'conversion' in message)):
            raise RuntimeError((case,result.returncode,message))
print('PASS malformed input dimensions, handedness, homogeneous row and invalid number')
