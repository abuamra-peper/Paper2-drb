"""Adapters on tiny files written in the documented formats (no real data needed)."""
import gzip

import numpy as np
import pandas as pd

from drb.adapters import azure_v2 as az
from drb.adapters import bitbrains as bb

VT_COLS = ["vmid", "subscriptionid", "deploymentid", "vmcreated", "vmdeleted", "maxcpu", "avgcpu", "p95maxcpu",
           "vmcategory", "vmcorecountbucket", "vmmemorybucket"]
RD_COLS = ["timestamp", "vmid", "mincpu", "maxcpu", "avgcpu"]


def test_azure_vmtable_selection_and_readings(tmp_path):
    vt = tmp_path / "vmtable.csv.gz"
    rows = ["a,s1,d1,0,2592000,90,20,80,Delay-insensitive,2,4",
            "b,s1,d1,0,86400,90,20,80,Interactive,>24,>64",           # too short
            "c,s2,d2,300,2592000,90,20,80,Unknown,>24,>64"]
    with gzip.open(vt, "wt") as f:
        f.write("\n".join(rows) + "\n")
    t = az.read_vmtable(vt, VT_COLS)
    sel = az.select_vms(t, 10, 0, 28, {"2": 2, ">24": 32}, {"4": 4, ">64": 128})
    assert sel["vmid"].tolist() == ["a", "c"]
    assert sel["vcpu"].tolist() == [2.0, 32.0] and sel["mem_gb"].tolist() == [4.0, 128.0]
    rd = tmp_path / "vm_cpu_readings-file-1-of-195.csv.gz"
    with gzip.open(rd, "wt") as f:
        f.write("0,a,1,50,25\n0,b,1,50,25\n300,c,2,80,40\n600,a,3,70,35\n")
    avg = np.full((2, 8640), np.nan, np.float32)
    mx = np.full((2, 8640), np.nan, np.float32)
    kept = az.accumulate_readings(rd, RD_COLS, pd.Index(sel["vmid"]), avg, mx)
    assert kept == 3
    assert avg[0, 0] == np.float32(0.25) and avg[0, 2] == np.float32(0.35) and avg[1, 1] == np.float32(0.40)
    assert mx[1, 1] == np.float32(0.80)


def test_bitbrains_build(tmp_path):
    d = tmp_path / "Rnd" / "2013-7"
    d.mkdir(parents=True)
    hdr = ("Timestamp [ms];\tCPU cores;\tCPU capacity provisioned [MHZ];\tCPU usage [MHZ];\tCPU usage [%];\t"
           "Memory capacity provisioned [KB];\tMemory usage [KB];\tDisk read throughput [KB/s];\t"
           "Disk write throughput [KB/s];\tNetwork received throughput [KB/s];\tNetwork transmitted throughput [KB/s]")
    lines = [hdr] + [f"{1372629600 + 300 * k};\t4;\t10000;\t2500;\t25.0;\t8388608;\t4194304;\t0;\t0;\t0;\t0" for k in range(5)]
    (d / "1.csv").write_text("\n".join(lines) + "\n")
    meta, arrays, info = bb.build(tmp_path / "Rnd")
    assert meta.loc[0, "vcpu"] == 4 and abs(meta.loc[0, "mem_gb"] - 8.0) < 1e-9
    assert np.allclose(arrays["cpu"][0, :5], 0.25) and np.allclose(arrays["mem"][0, :5], 0.5)


def test_azure_v1_exact_sizes():
    """V1 vmtable gives exact core count and memory (GB); no bucket map."""
    vt = pd.DataFrame({"vmid": ["a", "b", "a"], "subscriptionid": "s", "deploymentid": "d", "vmcreated": 0,
                       "vmdeleted": 30 * 86400, "maxcpu": 1.0, "avgcpu": 1.0, "p95maxcpu": 1.0,
                       "vmcategory": "Unknown", "vmcorecountbucket": ["4", "16", "4"],
                       "vmmemorybucket": ["7", "112", "7"]})
    sel = az.select_vms(vt, 10, 0, 28.0, None, None)
    assert sel["vmid"].tolist() == ["a", "b"]            # duplicate vmid dropped
    assert sel["vcpu"].tolist() == [4.0, 16.0] and sel["mem_gb"].tolist() == [7.0, 112.0]


def test_population_filter_above_memory_floor(cat):
    """Only VMs whose start size is above the cheapest size holding their memory are kept; keep=None unchanged."""
    vt = pd.DataFrame({"vmid": list("abcd"), "subscriptionid": "s", "deploymentid": "d", "vmcreated": 0,
                       "vmdeleted": 30 * 86400, "maxcpu": 1.0, "avgcpu": 1.0, "p95maxcpu": 1.0,
                       "vmcategory": "Unknown", "vmcorecountbucket": ["1", "4", "8", "2"],
                       "vmmemorybucket": ["4", "8", "64", "16"]})
    allv = az.select_vms(vt, 10, 0, 28.0, None, None)
    dz = az.select_vms(vt, 10, 0, 28.0, None, None, keep=az.above_memory_floor(cat))
    # test catalogue: S1(1,4) S2(2,8) S4(4,16) S8(8,32) S16(16,64)
    assert allv["vmid"].tolist() == list("abcd")
    assert dz["vmid"].tolist() == ["b"]          # (4,8): start S4 > floor S2; (8,64): floor S16 = start
