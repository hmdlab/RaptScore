#!/usr/bin/env python3
"""
FastQ Count Analyzer - Python implementation for counting sequences per round

We based our implementation on the RaptRanker codebase (https://github.com/hmdlab/RaptRanker)
"""

import os
import csv
import json
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import argparse


class FastQCountAnalyzer:
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.parameters = self._load_parameters()
        self.sequence_counts = defaultdict(lambda: defaultdict(int))
        self.sequence_discovery_order = []  # Track the order sequences are first discovered

    def _load_parameters(self) -> Dict[str, Any]:
        """Load parameters from config file"""
        config_file = "config/fastq_to_csv_config.json"

        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Config file not found: {config_file}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in config file: {e}")

        if self.dataset_name not in config["datasets"]:
            available = list(config["datasets"].keys())
            raise ValueError(f"Dataset '{self.dataset_name}' not found. Available: {available}")

        return config["datasets"][self.dataset_name]

    def _process_fastq_file(self, file_info: Dict[str, Any]) -> Tuple[int, int, int, int]:
        """
        Process a single FastQ file and count sequences
        Returns: (rawdata_reads, trimmed_5, trimmed_3, total_reads)
        """
        file_path = os.path.expanduser(os.path.expandvars(file_info["file_path"]))
        round_id = file_info["round_id"]

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"FastQ file not found: {file_path}")

        forward_primer = self.parameters["forward_primer"]
        reverse_primer = self.parameters["reverse_primer"]
        min_length = self.parameters["sequence_minimum_length"]
        max_length = self.parameters["sequence_maximum_length"]

        rawdata_reads = 0
        trimmed_5 = 0
        trimmed_3 = 0
        total_reads = 0

        try:
            with open(file_path, 'r') as f:
                while True:
                    # Read FastQ format: header, sequence, +, quality
                    header = f.readline()
                    if not header:
                        break

                    sequence = f.readline().strip()
                    plus_line = f.readline()
                    quality = f.readline()

                    if not sequence:
                        break

                    rawdata_reads += 1

                    # Check for reverse primer
                    if reverse_primer in sequence:
                        rr = sequence.rfind(reverse_primer)
                        trimmed_3 += 1

                        # Check for forward primer
                        if forward_primer in sequence:
                            ff = sequence.find(forward_primer) + len(forward_primer)
                            trimmed_5 += 1

                            random_length = rr - ff

                            # Check length constraints
                            if min_length <= random_length <= max_length:
                                total_reads += 1
                                extracted_seq = sequence[ff:rr]

                                # Track sequence discovery order (first appearance)
                                if extracted_seq not in self.sequence_counts:
                                    self.sequence_discovery_order.append(extracted_seq)

                                # Count this sequence for this round
                                self.sequence_counts[extracted_seq][round_id] += 1

        except Exception as e:
            raise RuntimeError(f"Error processing file {file_path}: {e}")

        return rawdata_reads, trimmed_5, trimmed_3, total_reads

    def process_all_files(self) -> Dict[int, Dict[str, int]]:
        """Process all input files and return statistics"""
        round_stats = {}

        print("Processing FastQ files...")

        for file_info in self.parameters["input_file_list"]:
            round_id = file_info["round_id"]
            round_name = file_info["round_name"]

            print(f"Processing round {round_id} ({round_name}): {file_info['file_path']}")

            rawdata_reads, trimmed_5, trimmed_3, total_reads = self._process_fastq_file(file_info)

            # Count unique sequences for this round
            unique_reads = len([seq for seq, counts in self.sequence_counts.items()
                               if counts[round_id] > 0])

            round_stats[round_id] = {
                "round_name": round_name,
                "rawdata_reads": rawdata_reads,
                "trimmed_5": trimmed_5,
                "trimmed_3": trimmed_3,
                "total_reads": total_reads,
                "unique_reads": unique_reads
            }

            print(f"\t imported successfully.")
            print(f"\t inputted : {rawdata_reads}")
            print(f"\t filtered : {total_reads}")
            print(f"\t unique : {unique_reads}")

            if total_reads == 0 or unique_reads == 0:
                raise RuntimeError(
                    "Error: couldn't find any sequence to be analysed.\n"
                    "Please check 'forward_primer' and 'reverse_primer' parameters are correct."
                )

        return round_stats

    def export_score_csv(self, output_path: str) -> None:
        """Export results to score.csv"""
        print("Exporting score csv...")

        output_file = os.path.join(output_path, "score.csv")

        # Ensure output directory exists
        os.makedirs(output_path, exist_ok=True)

        if os.path.exists(output_file):
            raise FileExistsError(f'"{output_file}" already exists.')

        # Get round information
        round_ids = sorted([info["round_id"] for info in self.parameters["input_file_list"]])
        round_names = {info["round_id"]: info["round_name"]
                      for info in self.parameters["input_file_list"]}

        # Prepare header (only seq_id, sequence, and count columns)
        header = ["seq_id", "sequence"]

        # Add count columns
        for round_id in round_ids:
            header.append(f"{round_names[round_id]}_Count")

        try:
            with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(header)

                # Use discovery order for seq_id assignment
                for seq_id, sequence in enumerate(self.sequence_discovery_order, 1):
                    row = [seq_id, sequence]

                    # Add counts
                    for round_id in round_ids:
                        count = self.sequence_counts[sequence][round_id]
                        row.append(count)

                    writer.writerow(row)

        except Exception as e:
            raise RuntimeError(f"Error writing score.csv: {e}")

        print(f"Finished score csv exporting to {output_file}")

    def run(self) -> None:
        """Main execution method"""
        print("Starting FastQ Count Analysis...")

        # Process all files
        round_stats = self.process_all_files()

        # Export results
        output_path = self.parameters.get("analysis_output_path", "./")
        self.export_score_csv(output_path)

        print("Analysis completed successfully!")


def main():
    parser = argparse.ArgumentParser(description="FastQ Count Analyzer")
    parser.add_argument("dataset", help="Dataset name (DatasetA, DatasetB, or DatasetC)")

    args = parser.parse_args()

    try:
        analyzer = FastQCountAnalyzer(args.dataset)
        analyzer.run()
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())