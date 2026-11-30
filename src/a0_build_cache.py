"""Parse every pcap once and cache to cache/csi.h5. Raw pcaps are opened read-only."""
import os, re, sys, json, collections
import numpy as np, h5py, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import DATA_DIR, CACHE, CACHE_H5, read_nexmon_pcap

PAT = re.compile(r"test(\d+)_(\d+)\.pcap")


def work(fn):
    path = os.path.join(DATA_DIR, fn)
    m = PAT.fullmatch(fn)
    loc, ang = int(m.group(1)), int(m.group(2))
    try:
        d, skip = read_nexmon_pcap(path)
    except Exception as e:  # logged in manifest
        return dict(file=fn, location=loc, angle=ang, error=str(e)), None
    n = len(d["ts"])
    nsub = collections.Counter(len(c) for c in d["csi"])
    keep = [i for i, c in enumerate(d["csi"]) if len(c) == 128]
    info = dict(file=fn, location=loc, angle=ang, size=os.path.getsize(path), error="",
                n_records=skip["records"], n_csi=n, n_csi128=len(keep),
                nsub_counts=json.dumps(dict(nsub)),
                **{"skip_" + k: v for k, v in skip.items() if k != "records"},
                variants=json.dumps(dict(collections.Counter(d["variant"]))),
                macs=json.dumps(dict(collections.Counter(d["mac"]))),
                chanspecs=json.dumps({hex(k): v for k, v in collections.Counter(d["chanspec"]).items()}),
                chips=json.dumps({hex(k): v for k, v in collections.Counter(d["chip"]).items()}),
                core_ss=json.dumps({f"{c}/{s}": v for (c, s), v in collections.Counter(zip(d["core"], d["ss"])).items()}),
                fc_counts=json.dumps({hex(k) if k is not None else "none": v for k, v in collections.Counter(d["fc"]).items()}),
                ts_first=min(d["ts"]) if n else np.nan, ts_last=max(d["ts"]) if n else np.nan)
    if not keep:
        return info, None
    arr = dict(
        location=np.full(len(keep), loc, np.int16), angle=np.full(len(keep), ang, np.int16),
        pkt=np.array(keep, np.int32), ts=np.array([d["ts"][i] for i in keep], np.float64),
        fc=np.array([d["fc"][i] if d["fc"][i] is not None else -1 for i in keep], np.int16),
        rssi=np.array([d["rssi"][i] if d["rssi"][i] is not None else 127 for i in keep], np.int16),
        seq=np.array([d["seq"][i] for i in keep], np.int32),
        chanspec=np.array([d["chanspec"][i] for i in keep], np.int32),
        mac=np.array([int(d["mac"][i].replace(":", ""), 16) for i in keep], np.int64),
        csi=np.stack([d["csi"][i] for i in keep]).astype(np.complex64))
    return info, arr


if __name__ == "__main__":
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".pcap"))
    bad = [f for f in files if not PAT.fullmatch(f)]
    assert not bad, bad
    files.sort(key=lambda f: tuple(map(int, PAT.fullmatch(f).groups())))
    with Pool(12) as p:
        res = p.map(work, files, chunksize=16)
    infos = [r[0] for r in res]
    arrs = [r[1] for r in res]
    fid = np.concatenate([np.full(len(a["ts"]), i, np.int32) for i, a in enumerate(arrs) if a is not None])
    with h5py.File(CACHE_H5, "w") as h:
        h.create_dataset("file_id", data=fid)
        h.create_dataset("files", data=np.array(files, dtype="S"))
        for k in arrs[0] if arrs[0] is not None else []:
            h.create_dataset(k, data=np.concatenate([a[k] for a in arrs if a is not None]))
    pd.DataFrame(infos).to_csv(os.path.join(CACHE, "manifest_raw.csv"), index=False)
    print("files", len(files), "packets", len(fid))
