"""
genetic_algorithm_v2.py : GA ameliore (version memetique) pour VRPTW.
Base : la meilleure variante du TP precedent = tournoi + croisement 1 point + remplacement elitiste.

Ameliorations (chacune activable / desactivable pour pouvoir les comparer) :
  A. use_rbx       : croisement par ROUTES (RBX) : l'enfant herite de routes completes du parent 1
                     (au lieu d'une coupure aveugle dans la permutation) + reste dans l'ordre du parent 2.
  B. use_neigh_mut : mutation guidee par la geographie : un client est replace juste apres
                     un de ses k plus proches voisins (+ swap + inversion comme avant).
  C. use_ls        : recherche locale (relocate + 2-opt*) sur une partie des enfants, puis on re-encode
                     la solution amelioree dans le chromosome (apprentissage "lamarckien").
  D. use_immigrants: si le GA stagne, on remplace les moins bons par des copies mutees du meilleur
                     (diversification) -> evite la convergence prematuree.
  E. final_sa      : intensification finale : recuit simule v2 lance depuis la meilleure solution.

Meme API / meme format de retour que genetic_algorithm.py.
"""
import math
import random
import time

from metaheuristic_v2 import simulated_annealing_v2


def genetic_algorithm_v2(
    instance,
    init_routes=None,
    pop_size=100,
    max_evals=100000,
    p_cross=0.9,
    p_mut=0.3,
    tournament_size=3,
    lam=50.0,
    seed=0,
    time_limit=None,
    use_rbx=True,
    use_neigh_mut=True,
    use_ls=True,
    p_ls=0.15,            # proportion d'enfants ameliores par recherche locale
    ls_tries=150,         # nb de mouvements testes par recherche locale
    use_immigrants=True,
    stagnation=25,        # generations sans amelioration avant diversification
    final_sa=True,
    sa_iterations=150000,
    k_neighbors=10,
):
    rng = random.Random(seed)

    depot = instance["depot"]
    cap = instance["capacity"]
    cust = {c["id"]: c for c in instance["customers"]}
    ids = list(cust.keys())
    n = len(ids)

    # ---------- donnees precalculees ----------
    nodes = {0: depot, **cust}
    size = max(nodes) + 1
    D = [[0.0] * size for _ in range(size)]
    for i, a in nodes.items():
        for j, b in nodes.items():
            D[i][j] = math.hypot(a["x"] - b["x"], a["y"] - b["y"])
    ready, due, svc, dem = [0] * size, [0] * size, [0] * size, [0] * size
    for i, a in nodes.items():
        ready[i], due[i], svc[i], dem[i] = (
            a["ready_time"], a["due_time"], a["service_time"], a["demand"])
    t0, due0 = depot["ready_time"], depot["due_time"]
    neigh = {c: sorted((o for o in ids if o != c), key=lambda o: D[c][o])[:k_neighbors]
             for c in ids}

    # ---------- decodage glouton (identique au TP precedent) ----------
    def decode(perm):
        routes, cur = [], []
        total, d, t, prev, load = 0.0, 0.0, t0, 0, 0
        for c in perm:
            if cur:
                a = t + D[prev][c]
                if a < ready[c]:
                    a = ready[c]
                if (a <= due[c] and load + dem[c] <= cap
                        and a + svc[c] + D[c][0] <= due0):
                    d += D[prev][c]
                    load += dem[c]
                    t = a + svc[c]
                    prev = c
                    cur.append(c)
                    continue
                total += d + D[prev][0]
                routes.append(cur)
            a = t0 + D[0][c]
            if a < ready[c]:
                a = ready[c]
            cur = [c]
            d, load, t, prev = D[0][c], dem[c], a + svc[c], c
        if cur:
            total += d + D[prev][0]
            routes.append(cur)
        return total + lam * len(routes), total, routes

    def ev(route):
        """Distance d'une tournee, None si infaisable."""
        if not route:
            return 0.0
        t, prev, load, d = t0, 0, 0, 0.0
        for c in route:
            dd = D[prev][c]
            a = t + dd
            if a < ready[c]:
                a = ready[c]
            if a > due[c]:
                return None
            load += dem[c]
            if load > cap:
                return None
            d += dd
            t = a + svc[c]
            prev = c
        if t + D[prev][0] > due0:
            return None
        return d + D[prev][0]

    # ---------- evaluation avec compteur ----------
    state = {"evals": 0, "best_fit": float("inf"), "best_perm": None}
    history = []
    next_mark = [0]

    def evaluate(perm):
        """Retourne (fitness, perm, routes)."""
        fit, dist, routes = decode(perm)
        state["evals"] += 1
        if fit < state["best_fit"] - 1e-9:
            state["best_fit"], state["best_perm"] = fit, perm[:]
            state["best_dist"] = dist
        if state["evals"] >= next_mark[0]:
            history.append((state["evals"], state["best_dist"]))
            next_mark[0] += 1000
        return (fit, perm, routes)

    # ---------- recherche locale (relocate + 2-opt*) ----------
    def local_search(routes, tries):
        routes = [r[:] for r in routes]
        dists = [ev(r) for r in routes]
        rof = {}

        def rebuild():
            rof.clear()
            for k, r in enumerate(routes):
                for c in r:
                    rof[c] = k

        rebuild()
        for _ in range(tries):
            c = ids[rng.randrange(n)]
            a = rof[c]
            ra = routes[a]
            pos = ra.index(c)
            nb = neigh[c][rng.randrange(len(neigh[c]))]
            b = rof[nb]
            rb = routes[b]
            empty = False

            if rng.random() < 0.7:                      # ---- relocate ----
                new_a = ra[:pos] + ra[pos + 1:]
                if b == a:
                    q = new_a.index(nb) + rng.randrange(2)
                    cand = new_a[:q] + [c] + new_a[q:]
                    nd = ev(cand)
                    if nd is None or nd >= dists[a] - 1e-9:
                        continue
                    routes[a], dists[a] = cand, nd
                else:
                    q = rb.index(nb) + rng.randrange(2)
                    new_b = rb[:q] + [c] + rb[q:]
                    ndb = ev(new_b)
                    if ndb is None:
                        continue
                    nda = ev(new_a)
                    if nda is None:
                        continue
                    delta = nda + ndb - dists[a] - dists[b] - (lam if not new_a else 0.0)
                    if delta >= -1e-9:
                        continue
                    routes[a], dists[a] = new_a, nda
                    routes[b], dists[b] = new_b, ndb
                    empty = not new_a
            else:                                       # ---- 2-opt* (echange de queues) ----
                if a == b:
                    continue
                i = pos + 1
                j = rb.index(nb)
                new_a = ra[:i] + rb[j:]
                new_b = rb[:j] + ra[i:]
                nda, ndb = ev(new_a), ev(new_b)
                if nda is None or ndb is None:
                    continue
                gain = dists[a] + dists[b] - nda - ndb
                if not new_a or not new_b:
                    gain += lam
                if gain <= 1e-9:
                    continue
                routes[a], dists[a] = new_a, nda
                routes[b], dists[b] = new_b, ndb
                empty = (not new_a) or (not new_b)

            if empty:
                keep = [k for k, r in enumerate(routes) if r]
                routes = [routes[k] for k in keep]
                dists = [dists[k] for k in keep]
            rebuild()
        return routes

    # ---------- population initiale (comme avant : C&W + variantes + aleatoire) ----------
    pop = []
    if init_routes:
        base = [c for r in init_routes for c in r]
        pop.append(evaluate(base))
        while len(pop) < pop_size // 2:
            rr = [r[:] for r in init_routes]
            rng.shuffle(rr)
            p = [c for r in rr for c in r]
            for _ in range(rng.randrange(0, 4)):
                i, j = rng.sample(range(n), 2)
                p[i], p[j] = p[j], p[i]
            pop.append(evaluate(p))
    while len(pop) < pop_size:
        p = ids[:]
        rng.shuffle(p)
        pop.append(evaluate(p))

    # ---------- operateurs ----------
    def select_parent(sorted_pop):                     # tournoi (meilleure selection du TP precedent)
        cand = [sorted_pop[rng.randrange(len(sorted_pop))] for _ in range(tournament_size)]
        return min(cand, key=lambda x: x[0])

    def cx_one_point(p1, p2):
        cut = rng.randrange(1, n)
        head = p1[:cut]
        s = set(head)
        return head + [g for g in p2 if g not in s]

    def cx_rbx(par1, par2):
        """Croisement par routes : on garde ~la moitie des routes du parent 1 telles quelles."""
        routes1 = par1[2]
        chosen = [r for r in routes1 if rng.random() < 0.5]
        if not chosen:
            chosen = [routes1[rng.randrange(len(routes1))]]
        head = [c for r in chosen for c in r]
        s = set(head)
        return head + [g for g in par2[1] if g not in s]

    def mutate(p):
        if rng.random() < p_mut:
            r = rng.random()
            if use_neigh_mut and r < 0.4:               # deplacer un client pres d'un voisin proche
                c = ids[rng.randrange(n)]
                nb = neigh[c][rng.randrange(len(neigh[c]))]
                p.remove(c)
                p.insert(p.index(nb) + rng.randrange(2), c)
            else:
                i, j = sorted(rng.sample(range(n), 2))
                if rng.random() < 0.5:
                    p[i], p[j] = p[j], p[i]
                else:
                    p[i:j + 1] = p[i:j + 1][::-1]
        return p

    def make_child(sorted_pop):
        par1, par2 = select_parent(sorted_pop), select_parent(sorted_pop)
        if rng.random() < p_cross:
            child = cx_rbx(par1, par2) if use_rbx else cx_one_point(par1[1], par2[1])
        else:
            child = par1[1][:]
        child = mutate(child)
        res = evaluate(child)
        if use_ls and rng.random() < p_ls:
            improved = local_search(res[2], ls_tries)
            perm = [c for r in improved for c in r]
            res2 = evaluate(perm)
            if res2[0] < res[0]:
                res = res2
        return res

    # ---------- boucle principale : remplacement elitiste (mu + lambda) ----------
    start = time.time()

    def out_of_time():
        return time_limit and time.time() - start > time_limit

    pop.sort(key=lambda x: x[0])
    best_seen = pop[0][0]
    no_improve = 0

    while state["evals"] < max_evals and not out_of_time():
        offspring = [make_child(pop) for _ in range(pop_size)]
        merged, seen = [], set()
        for ind in sorted(pop + offspring, key=lambda x: x[0]):
            key = tuple(ind[1])
            if key not in seen:
                seen.add(key)
                merged.append(ind)
        pop = merged[:pop_size]
        while len(pop) < pop_size:
            p = ids[:]
            rng.shuffle(p)
            pop.append(evaluate(p))
        pop.sort(key=lambda x: x[0])

        # D. diversification si stagnation
        if pop[0][0] < best_seen - 1e-9:
            best_seen, no_improve = pop[0][0], 0
        else:
            no_improve += 1
        if use_immigrants and no_improve >= stagnation:
            keep = int(pop_size * 0.5)
            new_pop = pop[:keep]
            while len(new_pop) < pop_size:
                p = pop[rng.randrange(min(10, len(pop)))][1][:]
                for _ in range(rng.randrange(3, 10)):    # copie fortement mutee du meilleur
                    i, j = sorted(rng.sample(range(n), 2))
                    if rng.random() < 0.5:
                        p[i], p[j] = p[j], p[i]
                    else:
                        p[i:j + 1] = p[i:j + 1][::-1]
                new_pop.append(evaluate(p))
            pop = sorted(new_pop, key=lambda x: x[0])
            no_improve = 0

    # ---------- meilleure solution ----------
    _, dist, routes = decode(state["best_perm"])

    # E. intensification finale par recuit simule v2 (hybridation GA + SA)
    if final_sa and sa_iterations > 0:
        sa = simulated_annealing_v2(
            instance, routes, iterations=sa_iterations, seed=seed,
            lam=lam, t_start=5.0, t_end=0.1)
        if sa["distance"] + lam * sa["vehicles"] < dist + lam * len(routes):
            routes, dist = sa["routes"], sa["distance"]

    execution_time = time.time() - start
    history.append((state["evals"], dist))
    return {
        "routes": routes,
        "distance": dist,
        "vehicles": len(routes),
        "execution_time": execution_time,
        "history": history,
    }
