#!/usr/bin/env python3
import argparse
import gzip
import random
import time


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

def evaluate_fitness(clauses, individual):
    """count satisfied clauses for an individual (bytearray)."""
    count = 0
    for clause in clauses:
        for lit in clause:
            if lit > 0:
                if individual[lit - 1] == 1:
                    count += 1
                    break
            else:
                if individual[(-lit) - 1] == 0:
                    count += 1
                    break
    return count


def tournament_select(population, fitnesses, k):
    """select one individual via tournament selection."""
    indices = random.sample(range(len(population)), k)
    best_idx = max(indices, key=lambda i: fitnesses[i])
    return population[best_idx]


def uniform_crossover(parent1, parent2):
    """produce two children via uniform crossover."""
    n = len(parent1)
    child1 = bytearray(n)
    child2 = bytearray(n)
    for i in range(n):
        if random.random() < 0.5:
            child1[i] = parent1[i]
            child2[i] = parent2[i]
        else:
            child1[i] = parent2[i]
            child2[i] = parent1[i]
    return child1, child2


def bitflip_mutate(individual, mutation_rate):
    """mutate individual by flipping each bit with given probability."""
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            individual[i] ^= 1


def run_ea(clauses, num_vars, time_budget, pop_size=100, tourn_size=3, mut_rate=None):
    """run one repetition of the ga. returns (t, nsat, xbest_str)."""
    if mut_rate is None:
        mut_rate = 1.0 / num_vars

    # init population
    population = [bytearray(random.getrandbits(1) for _ in range(num_vars))
                  for _ in range(pop_size)]
    fitnesses = [evaluate_fitness(clauses, ind) for ind in population]

    # track best
    best_idx = max(range(pop_size), key=lambda i: fitnesses[i])
    best_fitness = fitnesses[best_idx]
    best_individual = bytearray(population[best_idx])

    generation = 0
    start_time = time.time()

    while time.time() - start_time < time_budget:
        new_pop = [bytearray(best_individual)]  # elitism
        new_fit = [best_fitness]

        while len(new_pop) < pop_size:
            p1 = tournament_select(population, fitnesses, tourn_size)
            p2 = tournament_select(population, fitnesses, tourn_size)
            c1, c2 = uniform_crossover(p1, p2)
            bitflip_mutate(c1, mut_rate)
            bitflip_mutate(c2, mut_rate)

            new_pop.append(c1)
            new_fit.append(evaluate_fitness(clauses, c1))

            if len(new_pop) < pop_size:
                new_pop.append(c2)
                new_fit.append(evaluate_fitness(clauses, c2))

        population = new_pop
        fitnesses = new_fit
        generation += 1

        # update best
        gen_best = max(range(len(population)), key=lambda i: fitnesses[i])
        if fitnesses[gen_best] > best_fitness:
            best_fitness = fitnesses[gen_best]
            best_individual = bytearray(population[gen_best])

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
