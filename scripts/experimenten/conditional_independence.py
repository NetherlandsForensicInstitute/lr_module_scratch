from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.stats.dist_dependence_measures import distance_correlation

#  .../lr_module_scratch/ has to be the working directory further on

#  Read LR results for all types of traces (make sure that all_types_analysis.yaml is run)
bf_lrs_path = "output/all_types_independence_filtered/bf_cmc/modules.csv"
fp_lrs_path = "output/all_types_independence_filtered/fp_cmc/modules.csv"
as_lrs_path = "output/all_types_independence_filtered/as_ccf/modules.csv"

bf_data = pd.read_csv(bf_lrs_path)
fp_data = pd.read_csv(fp_lrs_path)
as_data = pd.read_csv(as_lrs_path)

#  Merge results for each pair of types of traces
bf_fp_data_merged = pd.merge(bf_data, fp_data, on=["source_ids.0", "source_ids.1"], how="inner")
bf_as_data_merged = pd.merge(bf_data, as_data, on=["source_ids.0", "source_ids.1"], how="inner")
fp_as_data_merged = pd.merge(fp_data, as_data, on=["source_ids.0", "source_ids.1"], how="inner")

# Add cmc/n column for BF and FP
bf_fp_data_merged["cmc/n bf"] = bf_fp_data_merged["features.0_x"] / bf_fp_data_merged["features.1_x"]
bf_fp_data_merged["cmc/n fp"] = bf_fp_data_merged["features.0_y"] / bf_fp_data_merged["features.1_y"]
bf_as_data_merged["cmc/n bf"] = bf_as_data_merged["features.0"] / bf_as_data_merged["features.1"]
fp_as_data_merged["cmc/n fp"] = fp_as_data_merged["features.0"] / fp_as_data_merged["features.1"]


def plot_conditional_results(merged_data, name_x, name_y, type_1_name, type_2_name, output_folder, name_output):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for ax, hypothesis, hypothesis_name in [(ax1, 1, "Hypothesis 1"), (ax2, 0, "Hypothesis 2")]:
        subset = merged_data[merged_data["label_x"] == hypothesis]
        sns.scatterplot(data=subset, x=name_x, y=name_y, ax=ax, color="steelblue", s=10)
        dcor = distance_correlation(subset[name_x], subset[name_y])
        ax.set_title(f"{hypothesis_name} (dcor = {dcor:.3f}, n = {len(subset)})")
        ax.set_xlabel(type_1_name)
        ax.set_ylabel(type_2_name)
    plt.tight_layout()
    plt.savefig(f"{output_folder}/{name_output}", dpi=300)


output_folder = Path("output/all_types_independence_filtered/scores")
output_folder.mkdir(exist_ok=True)
# plot BF versus FP scores under H1 and H2
plot_conditional_results(bf_fp_data_merged, "cmc/n bf", "cmc/n fp", "BF CMC/N", "FP CMC/N", output_folder,"bf_fp_scores")
# plot BF versus AS scores under H1 and H2
plot_conditional_results(bf_as_data_merged, "cmc/n bf", "features", "BF CMC/N", "AS CCF", output_folder, "bf_as_scores")
# plot FP versus AS scores under H1 and H2
plot_conditional_results(fp_as_data_merged, "cmc/n fp", "features", "FP CMC/N", "AS CCF", output_folder, "fp_as_scores")

# Plot LLR results of two types of trace, under both hypotheses
for no_bounds in [True, False]:
    if no_bounds:
        output_folder = Path("output/all_types_independence_filtered/lrs_unbound")
        output_folder.mkdir(exist_ok=True)
        plot_conditional_results(bf_fp_data_merged, "mcmc.0_x", "mcmc.0_y", "BF LLR", "FP LLR", output_folder, "bf_fp_lrs")
        plot_conditional_results(bf_as_data_merged, "mcmc.0", "bootstrap.1", "BF LLR", "AS LLR", output_folder, "bf_as_lrs")
        plot_conditional_results(fp_as_data_merged, "mcmc.0", "bootstrap.1", "FP LLR", "AS LLR", output_folder, "fp_as_lrs")
    else:
        output_folder = Path("output/all_types_independence_filtered/lrs_bound")
        output_folder.mkdir(exist_ok=True)
        plot_conditional_results(bf_fp_data_merged, "bounder.0_x", "bounder.0_y", "BF LLR", "FP LLR", output_folder, "bf_fp_lrs")
        plot_conditional_results(bf_as_data_merged, "bounder.0_x", "bounder.1_y", "BF LLR", "AS LLR", output_folder, "bf_as_lrs")
        plot_conditional_results(fp_as_data_merged, "bounder.0_x", "bounder.1_y", "FP LLR", "AS LLR", output_folder, "fp_as_lrs")
