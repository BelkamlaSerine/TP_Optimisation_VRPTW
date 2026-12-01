"""
compare_ga_v2.py : TP semaine 2 - on part de la meilleure variante (tournoi + 1 point + elitiste)
et on ajoute UNE amelioration a chaque ligne, pour voir l'apport de chacune.
Instance : Homberger C1_2_1 (200 clients). Memes graines 0..4 que la semaine derniere.
"""
import csv
import os
import statistics

from data_loader import load_homberger_instance
from heuristic_method import validate_solution
from metaheuristic import heuristic_initialization
from genetic_algorithm import genetic_algorithm
from genetic_algorithm_v2 import genetic_algorithm_v2

INSTANCE_FILE = "C1_2_1.TXT"
BKS = 2704.57
N_RUNS = 5
MAX_EVALS = 100000
POP_SIZE = 100

instance = load_homberger_instance(INSTANCE_FILE)
init = heuristic_initialization(instance, "clarke_wright")

OFF = dict(use_rbx=False, use_neigh_mut=False, use_ls=False, use_immigrants=False, final_sa=False)

# (nom, fonction, parametres)
CONFIGS = [
    ("G0 baseline (tournoi+1P+elitiste)", genetic_algorithm,
     dict(selection="tournament", crossover="one_point", replacement="elitist")),
    ("G1 + croisement par routes (RBX)", genetic_algorithm_v2, {**OFF, "use_rbx": True}),
    ("G2 + mutation guidee (voisins)", genetic_algorithm_v2,
     {**OFF, "use_rbx": True, "use_neigh_mut": True}),
    ("G3 + recherche locale (memetique)", genetic_algorithm_v2,
     {**OFF, "use_rbx": True, "use_neigh_mut": True, "use_ls": True}),
    ("G4 + immigrants (anti-stagnation)", genetic_algorithm_v2,
     {**OFF, "use_rbx": True, "use_neigh_mut": True, "use_ls": True, "use_immigrants": True}),
    ("G5 + recuit final (GA+SA)", genetic_algorithm_v2, {}),   # tout active
]

rows, histories = [], {}
for name, fn, kw in CONFIGS:
    for run in range(N_RUNS):
        res = fn(instance, init, pop_size=POP_SIZE, max_evals=MAX_EVALS, seed=run, **kw)
        val = validate_solution(instance, res)
        gap = (res["distance"] - BKS) / BKS * 100
        rows.append(dict(Config=name, Run=run + 1, Best_Solution=round(res["distance"], 2),
                         BKS=BKS, Gap=round(gap, 2), Vehicles=res["vehicles"],
                         Time=round(res["execution_time"], 2),
                         Feasible=val["solution_feasible"]))
        if run == 0:
            histories[name] = res["history"]
        print(f"{name:38s} run {run + 1}: Best Solution = {res['distance']:9.2f} | BKS = {BKS} "
              f"| gap = {gap:6.2f}% | {res['vehicles']} veh | feasible={val['solution_feasible']}")

os.makedirs("results", exist_ok=True)
with open("results/ga_improvement.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n" + "=" * 100)
print(f"{'Config':40s}{'Moy.':>10s}{'Best':>10s}{'Std':>8s}{'Veh':>6s}"
      f"{'Gap moy%':>10s}{'Gap best%':>11s}{'t(s)':>8s}")
for name, _, _ in CONFIGS:
    sub = [r for r in rows if r["Config"] == name]
    d = [r["Best_Solution"] for r in sub]
    print(f"{name:40s}{statistics.mean(d):10.2f}{min(d):10.2f}"
          f"{(statistics.stdev(d) if len(d) > 1 else 0):8.2f}"
          f"{statistics.mean(r['Vehicles'] for r in sub):6.1f}"
          f"{(statistics.mean(d) - BKS) / BKS * 100:10.2f}"
          f"{(min(d) - BKS) / BKS * 100:11.2f}"
          f"{statistics.mean(r['Time'] for r in sub):8.1f}")
print("Saved: results/ga_improvement.csv")

try:
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    for name, hist in histories.items():
        ax1.plot([h[0] for h in hist], [h[1] for h in hist], label=name)
    ax1.axhline(BKS, color="green", ls="--", label=f"BKS {BKS}")
    ax1.set_xlabel("Evaluations")
    ax1.set_ylabel("Best distance")
    ax1.set_title("Convergence (seed 0)")
    ax1.legend(fontsize=7)
    ax1.grid(True)

    names = [c[0] for c in CONFIGS]
    means = [statistics.mean(r["Best_Solution"] for r in rows if r["Config"] == nm) for nm in names]
    ax2.bar(range(len(names)), means)
    ax2.axhline(BKS, color="green", ls="--", label=f"BKS {BKS}")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax2.set_ylim(BKS * 0.97, max(means) * 1.02)
    ax2.set_ylabel("Distance moyenne (5 runs)")
    ax2.set_title("Apport de chaque amelioration")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("results/ga_improvement.png", dpi=150)
    print("Plot saved in: results/ga_improvement.png")
except ImportError:
    print("matplotlib non installe : pip install matplotlib")
