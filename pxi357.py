#!/usr/bin/env python3
import argparse
import gzip
import time
import numpy as np


# --- exercise 1: clause satisfaction ---

def check_clause(clause_str, assignment):
    """check if a single clause is satisfied by the assignment."""
    tokens = clause_str.split()
    for token in tokens[1:]:  # skip weight (first token)
        lit = int(token)
        if lit == 0:
            break
        if lit > 0:
            if assignment[lit - 1] == '1':
                return 1
        else:
            if assignment[(-lit) - 1] == '0':
                return 1
    return 0


# --- exercise 2: wdimacs parsing ---

def parse_wdimacs(filepath):
    """parse a wdimacs file, return (num_vars, num_clauses, clauses)."""
    clauses = []
    num_vars = 0
    num_clauses = 0

    opener = gzip.open if filepath.endswith('.gz') else open
    with opener(filepath, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('c'):
                continue
            if line.startswith('p'):
                parts = line.split()
                num_vars = int(parts[2])
                num_clauses = int(parts[3])
                continue
            # clause line: skip weight, collect literals until 0
            tokens = line.split()
            literals = []
            for token in tokens[1:]:
                lit = int(token)
                if lit == 0:
                    break
                literals.append(lit)
            clauses.append(literals)

    return num_vars, num_clauses, clauses


def count_satisfied(clauses, assignment):
    """count how many clauses are satisfied by the assignment."""
    count = 0
    for clause in clauses:
        for lit in clause:
            if lit > 0:
                if assignment[lit - 1] == '1':
                    count += 1
                    break
            else:
                if assignment[(-lit) - 1] == '0':
                    count += 1
                    break
    return count


# --- exercise 3: evolutionary algorithm ---

def build_clause_arrays(clauses, num_vars):
    """precompute clause structure for vectorized fitness and incremental local search."""
    num_clauses = len(clauses)
    pos_mask = np.zeros((num_clauses, num_vars), dtype=np.int8)
    neg_mask = np.zeros((num_clauses, num_vars), dtype=np.int8)
    # var_clauses[v] = list of clause indices containing variable v
    var_clauses = [[] for _ in range(num_vars)]
    for i, clause in enumerate(clauses):
        for lit in clause:
            if lit > 0:
                pos_mask[i, lit - 1] = 1
                var_clauses[lit - 1].append(i)
            else:
                neg_mask[i, (-lit) - 1] = 1
                var_clauses[(-lit) - 1].append(i)
    return pos_mask, neg_mask, var_clauses


def evaluate_pop(pop, pos_mask, neg_mask):
    """vectorized fitness for entire population."""
    pos_hits = pop @ pos_mask.T
    neg_hits = (1 - pop) @ neg_mask.T
    satisfied = (pos_hits + neg_hits) > 0
    return satisfied.sum(axis=1)


def clause_sat_counts(ind, pos_mask, neg_mask):
    """per-clause satisfaction count (how many literals satisfied) for local search."""
    pos_hits = ind @ pos_mask.T
    neg_hits = (1 - ind) @ neg_mask.T
    return pos_hits + neg_hits  # >0 means satisfied


def local_search(ind, pos_mask, neg_mask, var_clauses, max_passes=2):
    """incremental first-improvement local search.
    only recomputes clauses affected by each flip."""
    sat = clause_sat_counts(ind, pos_mask, neg_mask).astype(np.int32)
    current_fit = int(np.sum(sat > 0))
    n = len(ind)

    for _ in range(max_passes):
        improved = False
        order = np.random.permutation(n)
        for i in order:
            affected = var_clauses[i]
            if not affected:
                continue
            # compute delta: how fitness changes if we flip bit i
            delta = 0
            for c in affected:
                was_sat = sat[c] > 0
                # flipping bit i: if positive literal, contribution changes by -1/+1
                # if negative literal, contribution changes by +1/-1
                change = 0
                if pos_mask[c, i]:
                    change += -1 if ind[i] == 1 else 1
                if neg_mask[c, i]:
                    change += 1 if ind[i] == 1 else -1
                new_sat_count = sat[c] + change
                now_sat = new_sat_count > 0
                if now_sat and not was_sat:
                    delta += 1
                elif was_sat and not now_sat:
                    delta -= 1
            if delta > 0:
                # apply the flip
                ind[i] ^= 1
                for c in affected:
                    change = 0
                    if pos_mask[c, i]:
                        change += 1 if ind[i] == 1 else -1
                    if neg_mask[c, i]:
                        change += -1 if ind[i] == 1 else 1
                    sat[c] += change
                current_fit += delta
                improved = True
        if not improved:
            break

    return ind, current_fit


def run_ea(clauses, num_vars, time_budget, pop_size=100, tourn_size=3, mut_rate=None):
    """run one repetition of the ga with local search. returns (t, nsat, xbest_str)."""
    if mut_rate is None:
        mut_rate = 1.0 / num_vars

    pos_mask, neg_mask, var_clauses = build_clause_arrays(clauses, num_vars)

    # init population as numpy array
    pop = np.random.randint(0, 2, size=(pop_size, num_vars), dtype=np.int8)
    fitnesses = evaluate_pop(pop, pos_mask, neg_mask)

    # track best
    best_idx = int(np.argmax(fitnesses))
    best_fitness = int(fitnesses[best_idx])
    best_individual = pop[best_idx].copy()

    generation = 0
    start_time = time.time()

    # spend 90% of time on GA, reserve 10% for final local search
    ga_budget = time_budget * 0.9

    while time.time() - start_time < ga_budget:
        new_pop = np.empty((pop_size, num_vars), dtype=np.int8)
        new_pop[0] = best_individual  # elitism

        # tournament selection for all parents at once
        idx = np.random.randint(0, pop_size, size=(pop_size - 1, 2, tourn_size))
        tourn_fit = fitnesses[idx]
        winners = idx[np.arange(pop_size - 1)[:, None], np.arange(2)[None, :],
                       np.argmax(tourn_fit, axis=2)]
        parents1 = pop[winners[:, 0]]
        parents2 = pop[winners[:, 1]]

        # uniform crossover
        mask = np.random.randint(0, 2, size=(pop_size - 1, num_vars), dtype=np.int8)
        children = np.where(mask, parents1, parents2)

        # bit-flip mutation
        mut_mask = np.random.random(size=(pop_size - 1, num_vars)) < mut_rate
        children ^= mut_mask.astype(np.int8)

        new_pop[1:] = children
        new_fit = evaluate_pop(new_pop, pos_mask, neg_mask)

        pop = new_pop
        fitnesses = new_fit
        generation += 1

        # update best
        gen_best = int(np.argmax(fitnesses))
        if fitnesses[gen_best] > best_fitness:
            best_fitness = int(fitnesses[gen_best])
            best_individual = pop[gen_best].copy()

    # final local search: polish best solution with remaining time
    ls_ind = best_individual.copy()
    ls_ind, ls_fit = local_search(ls_ind, pos_mask, neg_mask, var_clauses)
    if ls_fit > best_fitness:
        best_fitness = ls_fit
        best_individual = ls_ind

    t = generation * pop_size
    xbest_str = ''.join(str(b) for b in best_individual)
    return t, best_fitness, xbest_str


# --- main ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-question', type=int, required=True)
    parser.add_argument('-clause', type=str)
    parser.add_argument('-assignment', type=str)
    parser.add_argument('-wdimacs', type=str)
    parser.add_argument('-time_budget', type=int)
    parser.add_argument('-repetitions', type=int)
    args = parser.parse_args()

    if args.question == 1:
        print(check_clause(args.clause, args.assignment))

    elif args.question == 2:
        _, _, clauses = parse_wdimacs(args.wdimacs)
        print(count_satisfied(clauses, args.assignment))

    elif args.question == 3:
        num_vars, _, clauses = parse_wdimacs(args.wdimacs)
        for _ in range(args.repetitions):
            t, nsat, xbest = run_ea(clauses, num_vars, args.time_budget)
            print(f"{t}\t{nsat}\t{xbest}")


if __name__ == '__main__':
    main()
