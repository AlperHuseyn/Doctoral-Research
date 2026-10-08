import numpy as np

def summary(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(x) == 0:
        return {"n":0,"mean":None,"median":None,"RMS":None,"mean_absolute":None,
                "min":None,"q05":None,"q25":None,"q75":None,"q95":None,"q99":None,
                "max":None,"max_absolute":None}
    if not np.isfinite(x).all():
        raise ValueError("Summary must not silently omit nonfinite values.")
    return {"n":len(x),"mean":float(x.mean()),"median":float(np.median(x)),
            "RMS":float(np.sqrt(np.mean(x*x))),"mean_absolute":float(np.mean(np.abs(x))),
            "min":float(x.min()),"q05":float(np.quantile(x,.05)),
            "q25":float(np.quantile(x,.25)),"q75":float(np.quantile(x,.75)),
            "q95":float(np.quantile(x,.95)),"q99":float(np.quantile(x,.99)),
            "max":float(x.max()),"max_absolute":float(np.max(np.abs(x)))}