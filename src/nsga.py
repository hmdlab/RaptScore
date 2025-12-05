import random
import deap
import sys
from deap import base, creator, tools, algorithms
from deap.benchmarks.tools import hypervolume
import csv
import os
from datetime import datetime
import pandas as pd
import time
import argparse
import numpy as np
import multiprocessing
import sys
from ga_calc_raptscore_pipeline import ga_calc_raptscore

custom_min_max = {
    "score1": {"max": 0},
}


def log_command(path):
    # Construct the command string
    command = " ".join(sys.argv)
    # Write the command string to a log file
    with open(path, "w") as f:
        f.write(command + "\n")


def calculate_fitness(
    individual, population=None, Raptscore=None, seq_file=None, chromosome_length=30
):
    if truncation:
        sequence = [["A", "T", "C", "G", "X"][gene] for gene in individual]
    else:
        sequence = [["A", "T", "C", "G"][gene] for gene in individual]
    sequence = "".join(sequence)

    if truncation:
        sequence = sequence.replace("X", "")
    xextractedlength = len(sequence)
    index = population.index(individual)
    Raptscore = scale(
        Raptscore[index],
        "score1",
        1,
        seq_file,
        custom_min=seq_file.score1.min(),
        custom_max=custom_min_max["score1"]["max"],
    )

    scaled_lentgh = xextractedlength / chromosome_length
    if truncation:
        return Raptscore, scaled_lentgh
    else:
        return Raptscore


def scale(value, name, sign, seq_file, custom_min=None, custom_max=None):
    if custom_min is not None:
        min_value = custom_min
    else:
        min_value = seq_file.min()[name]

    if custom_max is not None:
        max_value = custom_max
    else:
        max_value = seq_file.max()[name]

    if sign == 1:
        # when bigger is better. Note FitnessMinMax setting
        scaled = (max_value - value) / abs(max_value - min_value)
    else:
        # when smaller is better
        scaled = (value - min_value) / abs(max_value - min_value)
    return scaled


def reverse_scale(value, name, sign, seq_file, custom_min=None, custom_max=None):
    if custom_min is not None:
        min_value = custom_min
    else:
        min_value = seq_file.min()[name]

    if custom_max is not None:
        max_value = custom_max
    else:
        max_value = seq_file.max()[name]

    if sign == 1:
        reverse_scaled = -1 * value * abs(max_value - min_value) + max_value
    else:
        reverse_scaled = value * abs(max_value - min_value) + min_value
    return reverse_scaled


def calc_Raptscore(population):
    now = datetime.now()
    date_time = now.strftime("%Y%m%d_%H%M%S")
    csv_file_path = os.path.join(os.getcwd(), f"out/ga/{date_time}/train.csv")
    if not os.path.exists(os.path.join(os.getcwd(), f"out/ga/{date_time}")):
        os.makedirs(os.path.join(os.getcwd(), f"out/ga/{date_time}"))
    with open(csv_file_path, "w", newline="") as csvfile:
        fieldnames = ["random_region", "activity"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for i, individual in enumerate(population):
            if truncation:
                writer.writerow(
                    {
                        "random_region": "".join(
                            [["A", "T", "C", "G", "X"][gene] for gene in individual]
                        ).replace("X", ""),
                        "activity": 0,
                    }
                )
            else:
                writer.writerow(
                    {
                        "random_region": "".join(
                            [["A", "T", "C", "G"][gene] for gene in individual]
                        ),
                        "activity": 0,
                    }
                )

    directory_name = os.path.dirname(csv_file_path)

    outputpath = ga_calc_raptscore(
        csv_file_path, round_num, selex_data_name, maxcoefpattern
    )

    # Assert that outputpath matches the expected result.csv path
    expected_outputpath = os.path.join(directory_name, "result.csv")
    assert outputpath == expected_outputpath, (
        f"outputpath ({outputpath}) does not match expected ({expected_outputpath})"
    )

    return pd.read_csv(outputpath).prediction.values


# define function to save
def save_sequence_with_prop(population, sequence_with_prop_path, chromosome_length):
    with open(sequence_with_prop_path, mode="w", newline="") as file:
        writer = csv.writer(file)
        if truncation:
            writer.writerow(["seq", "Raptscore", "length"])
        else:
            writer.writerow(["seq", "Raptscore"])

        # for individual in pareto_front:
        for individual in population:
            if truncation:
                sequence = "".join(
                    ["A", "T", "C", "G", "X"][gene] for gene in individual
                )
            else:
                sequence = "".join(["A", "T", "C", "G"][gene] for gene in individual)
            if NOBJ == 1:
                Raptscore = individual.fitness.values[0]
            elif NOBJ == 2 and truncation:
                Raptscore, xextractedlength = individual.fitness.values
                length = xextractedlength * chromosome_length
            else:
                raise ValueError("check objective number and truncation setting")
            Raptscore = reverse_scale(
                Raptscore,
                "score1",
                1,
                seq_file,
                custom_min=seq_file.score1.min(),
                custom_max=custom_min_max["score1"]["max"],
            )

            if truncation:
                writer.writerow([sequence, Raptscore, length])
            else:
                writer.writerow([sequence, Raptscore])


def calcraptscore_prop_assign(population, seq_file, args):
    if args.debug:
        offspring_size = len(population)
        Raptscore = np.random.rand(offspring_size)
    else:
        Raptscore = calc_Raptscore(population)

    results = toolbox.evaluate(population, Raptscore, seq_file, args.chromosome_length)

    for ind, result in zip(population, results):
        if NOBJ == 1:
            ind.fitness.values = (result,)
        else:
            ind.fitness.values = result


# Genetic algorithm
def genetic_algorithm(
    population,
    population_size,
    chromosome_length,
    crossover_rate,
    mutation_rate,
    max_generations,
    seq_file,
    args,
):
    for generation in range(max_generations):
        offspring = algorithms.varAnd(
            population, toolbox, cxpb=crossover_rate, mutpb=mutation_rate
        )
        calcraptscore_prop_assign(offspring, seq_file, args)
        population = toolbox.select(population + offspring, population_size)
        result_filename = os.path.join(
            os.getcwd(),
            f"out/ga/{result_dir_name}/population_generation{generation}.csv",
        )
        save_sequence_with_prop(population, result_filename, chromosome_length)

    return population


def evaluate_parallel(population, Raptscore, seq_file, chromosome_length):
    pool = multiprocessing.Pool(10)
    results = pool.starmap(
        calculate_fitness,
        [
            (ind, population, Raptscore, seq_file, chromosome_length)
            for ind in population
        ],
    )
    pool.close()
    pool.join()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some integers.")
    parser.add_argument("maxcoefpattern", type=str)
    parser.add_argument("--seq_file_path")
    parser.add_argument(
        "--algorithm",
        choices=["nsga2", "nsga3"],
        default="nsga3",
        help="Choose the algorithm to use (nsga2 or nsga3)",
    )
    parser.add_argument("--first_only", action="store_true")
    parser.add_argument("--debug", action="store_true")

    parser.add_argument("--nobj", type=int, default=2, help="Number of objectives")
    parser.add_argument("--p", type=int, default=12, help="P parameter (default: 12)")
    parser.add_argument("--round_num", type=str)
    parser.add_argument("--selex_data_name", type=str, help="SELEX data name")
    parser.add_argument(
        "--max_generations",
        type=int,
        default=2,
        help="Maximum number of generations (default: 2)",
    )
    parser.add_argument(
        "--population_size",
        type=int,
        default=100,
        help="Genetic algorithm Population size (default: 100)",
    )
    parser.add_argument(
        "--chromosome_length",
        type=int,
        default=30,
        help="Length of the chromosome (default: 30)",
    )
    truncation = True

    args = parser.parse_args()
    seq_file_path = args.seq_file_path
    population_size = args.population_size
    chromosome_length = args.chromosome_length

    NOBJ = args.nobj
    P = args.p

    round_num = args.round_num
    selex_data_name = args.selex_data_name
    max_generations = args.max_generations

    if truncation:
        NOBJ = 2

    if NOBJ == 1:
        creator.create("FitnessMinMax", base.Fitness, weights=(-1.0,))
    elif NOBJ == 2:
        creator.create("FitnessMinMax", base.Fitness, weights=(-1.0, -1.0))
    elif NOBJ == 3:
        creator.create("FitnessMinMax", base.Fitness, weights=(-1.0, -1.0, -1.0))
    else:
        raise ValueError("NOBJ must be 1, 2 or 3")

    creator.create("Individual", list, fitness=creator.FitnessMinMax)
    toolbox = base.Toolbox()

    start = time.time()

    crossover_rate = 0.8
    mutation_rate = 0.1
    random_seed = 42
    random.seed(random_seed)
    np.random.seed(random_seed)

    now = datetime.now()
    date_time = now.strftime("%Y%m%d_%H%M%S")

    description = ""
    if args.debug:
        description += "_debug"
    if args.first_only:
        description += "_first_only"
    if args.algorithm is not None:
        description += f"_{args.algorithm}"
    if args.maxcoefpattern is not None:
        maxcoefpattern = args.maxcoefpattern

    result_dir_name = f"{date_time}_result_{selex_data_name}_ps{population_size}_mg{max_generations}{description}"

    seq_file = pd.read_csv(seq_file_path)

    assert all(len(seq) == chromosome_length for seq in seq_file["random_region"]), (
        "All sequences in 'random_region' must have a length equal to chromosome_length"
    )

    if not os.path.exists(os.path.join(os.getcwd(), f"out/ga/{result_dir_name}")):
        os.makedirs(os.path.join(os.getcwd(), f"out/ga/{result_dir_name}"))

    log_command(os.path.join(os.getcwd(), f"out/ga/{result_dir_name}/command.txt"))

    if truncation:
        toolbox.register("attr_gene", random.randint, 0, 4)
    else:
        toolbox.register("attr_gene", random.randint, 0, 3)
    toolbox.register(
        "individual",
        tools.initRepeat,
        creator.Individual,
        toolbox.attr_gene,
        n=chromosome_length,
    )
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    population = toolbox.population(n=population_size)

    pool = multiprocessing.Pool(10)
    toolbox.register("map", pool.map)

    toolbox.register("evaluate", evaluate_parallel)
    toolbox.register("mate", tools.cxTwoPoint)

    if truncation:
        toolbox.register(
            "mutate", tools.mutUniformInt, low=0, up=4, indpb=mutation_rate
        )
    else:
        toolbox.register(
            "mutate", tools.mutUniformInt, low=0, up=3, indpb=mutation_rate
        )

    if NOBJ == 1:
        toolbox.register("select", tools.selBest)
    else:
        if args.algorithm == "nsga2":
            toolbox.register("select", tools.selNSGA2)
        elif args.algorithm == "nsga3":
            ref_points = tools.uniform_reference_points(NOBJ, P)
            toolbox.register("select", tools.selNSGA3, ref_points=ref_points)

    with open(seq_file_path, "r") as csvfile:
        reader = csv.DictReader(csvfile)
        for i, row in enumerate(reader):
            if i >= population_size:
                break
            sequence = row["random_region"]

            if truncation:
                individual = creator.Individual(
                    [["A", "T", "C", "G", "X"].index(base) for base in sequence]
                )
            else:
                individual = creator.Individual(
                    [["A", "T", "C", "G"].index(base) for base in sequence]
                )
            population[i] = individual

    calcraptscore_prop_assign(population, seq_file, args)

    result_filename = os.path.join(
        os.getcwd(), f"out/ga/{result_dir_name}/population_generation_00.csv"
    )
    save_sequence_with_prop(population, result_filename, chromosome_length)

    if not args.first_only:
        result = genetic_algorithm(
            population,
            population_size,
            chromosome_length,
            crossover_rate,
            mutation_rate,
            max_generations,
            seq_file,
            args,
        )

    execution_time = time.time() - start

    # Output and save execution time as text
    execution_time_file = os.path.join(
        os.getcwd(), f"out/ga/{result_dir_name}/execution_time.txt"
    )
    with open(execution_time_file, "w") as f:
        f.write(f"Execution time: {execution_time:.4f} seconds")
