"""Plan bounded actions using only objective values from a frozen problem."""
import numpy as np
import physopt as po
from physopt.planning import cem

if __name__=="__main__":
    target=np.array([.35,-.75])
    problem=po.Problem(np.zeros(2),lambda x,s:float(np.sum((x-target)**2)),bounds=(-np.ones(2),np.ones(2)))
    r=cem(problem,seed=42,population=60,iterations=12)
    print(r.status,r.x,r.fun,r.evaluations)
    if not r.usable or r.fun>2e-5: raise SystemExit(1)
