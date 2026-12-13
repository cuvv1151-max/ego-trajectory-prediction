"""Choose on Boston development, then report both test shards as one split."""
import json
import sys
import numpy as np
from experiments.multicity_split import ROOT, TRAIN, TEST, audit, digest, load
from experiments.multicity_eval import ALL, METHODS, SEEDS, hashes, check_choice
from experiments.corridor import masks
from experiments.evaluate_temporal import paired
from experiments.evaluate_multimodal import save

METRICS = ("mean_error","final_error","overlap","off_map","reaches_2m")


def choose(means):
    base = means["student"]
    valid = [m for m in METHODS if means[m]["all"] <= base["all"] and
             means[m]["slowing"] < base["slowing"]]
    return min(valid,key=lambda m:means[m]["slowing"]) if valid else "student"


def summarize(parts,stage):
    scores,pairs,activity = [],[],[]
    groups,parents,runs = {},[],{}
    for part in parts:
        d = load(part)
        g = masks(d)
        parents.append(d["parent"])
        for seed in SEEDS:
            with np.load(ROOT/f"eval_{part}_{seed}.npz") as z:
                assert z["split"].item()==digest() and json.loads(z["hashes"].item())==hashes()
                for k in ("T","parent"):
                    np.testing.assert_array_equal(z[k],d[k])
                active = z["active"]
                np.testing.assert_array_equal(g.setdefault("filled",active[0]),active[0])
                activity.append([part,seed,len(d["T"]),active[0].sum(),active.any(0).sum()])
                for m in ALL:
                    for metric in METRICS:
                        v = z[m+"/"+metric]
                        if m!="student":
                            inactive = ~active.any(0)
                            np.testing.assert_array_equal(v[inactive],z["student/"+metric][inactive])
                        runs.setdefault((m,seed,metric),[]).append(v)
        g["slowing_filled"] = g["slowing"] & g["filled"]
        for k,v in g.items():
            groups.setdefault(k,[]).append(v)
    parents = np.concatenate(parents)
    runs = {k:np.concatenate(v) for k,v in runs.items()}
    for m in ALL:
        for k in METRICS:
            runs[m,"mean",k] = np.mean([runs[m,s,k] for s in SEEDS],0)
    means = {m:{} for m in ALL}
    for group,masks_list in groups.items():
        mask = np.concatenate(masks_list)
        if not mask.any():
            continue
        ids = parents[mask]
        for (model,seed,k),v in runs.items():
            mean = v[mask].mean()
            scores.append([stage,model,seed,group,k,len(ids),len(set(ids)),mean])
            if seed=="mean" and k=="mean_error":
                means[model][group] = float(mean)
        for j,model in enumerate(ALL):
            for ref in ALL[:j]:
                for k in METRICS:
                    diff = (runs[model,"mean",k]-runs[ref,"mean",k])[mask]
                    pairs.append([stage,model,ref,group,k,*paired(diff,ids)])
    save("multicity_"+stage+"_scores","split model seed subset metric episodes drives value",scores)
    save("multicity_"+stage+"_pairs","split model reference subset metric delta low high drives_lower",pairs)
    save("multicity_"+stage+"_activity","partition seed episodes initial ever",activity)
    print(stage,{m:(v["all"],v["slowing"]) for m,v in means.items()})
    return means


if __name__=="__main__":
    if sys.argv[1]=="dev":
        audit((*TRAIN,"dev"))
        means = summarize(["dev"],"dev")
        frozen = dict(split=digest(),weights=hashes(),model=choose(means),means=means)
        file = ROOT/"choice.json"
        if file.exists() and json.loads(file.read_text())!=frozen:
            raise ValueError("Frozen selection changed")
        file.write_text(json.dumps(frozen,sort_keys=True,indent=2))
        print("Frozen",frozen["model"])
    elif sys.argv[1]=="test":
        selected = check_choice()["model"]
        rows = audit((*TRAIN,"dev",*TEST))
        save("multicity_partition","partition drives scenes episodes",rows)
        means = summarize(TEST,"test")
        save("multicity_choice","selected split_digest test_mean_error test_slowing_error",
             [[selected,digest(),means[selected]["all"],means[selected]["slowing"]]])
    else:
        raise ValueError(sys.argv[1])
