import numpy as np
import scipy.stats as stats
import sys

def confidence_interval(m, n, std, confidence=0.95):
    se = std/np.sqrt(n)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return  h

fname = sys.argv[1]
d = np.loadtxt(fname)
N = 1000
for i in range(4):
    for j in range(2):
        d[i,j*2+3] = confidence_interval(d[i,j*2+2], N, d[i,j*2+3], 0.95)

print(d)
