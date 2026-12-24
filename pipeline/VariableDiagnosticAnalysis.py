import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.mask import mask
from shapely.geometry import mapping


class VariableDiagnosticAnalysis:
    """
    Diagnostic analysis showing how predictor variables behave
    differently across cell categories (persistent, new predicted,
    new missed, true negatives).
    """

    def __init__(
    self,
    predictions_path,
    raster_path,
    truth_2022_path=None,
    truth_2023_path=None,
    defor_current_col="defor_2022",
    defor_future_col="defor_2023",
    pred_col="pred_defor",
    bands_per_variable=22,
    num_variables=3,
    variable_names=None,
    year_range=(2001, 2023),
    max_samples=100
):
        preds = gpd.read_file(predictions_path)
        print(f"Predictions columns: {preds.columns.tolist()}")

        # ALWAYS use external truth files if provided
        if truth_2022_path is not None:
            truth_2022 = gpd.read_file(truth_2022_path)
            if defor_current_col in preds.columns:
                preds = preds.drop(columns=[defor_current_col])
            preds = preds.merge(
                truth_2022[['grid_id', defor_current_col]],
                on='grid_id', how='inner'
            )
            print(f"Merged {defor_current_col} from truth_2022_path ({len(preds)} cells)")
        elif defor_current_col not in preds.columns:
            raise ValueError(f"'{defor_current_col}' not in predictions. Provide truth_2022_path.")

        if truth_2023_path is not None:
            truth_2023 = gpd.read_file(truth_2023_path)
            if defor_future_col in preds.columns:
                preds = preds.drop(columns=[defor_future_col])
            preds = preds.merge(
                truth_2023[['grid_id', defor_future_col]],
                on='grid_id', how='inner'
            )
            print(f"Merged {defor_future_col} from truth_2023_path ({len(preds)} cells)")
        elif defor_future_col not in preds.columns:
            raise ValueError(f"'{defor_future_col}' not in predictions. Provide truth_2023_path.")

        preds = preds.dropna(subset=[defor_current_col, defor_future_col])
        self.gdf = preds

        self.raster = rasterio.open(raster_path)
        self.defor_current = defor_current_col
        self.defor_future = defor_future_col
        self.pred_col = pred_col
        self.bands_per_variable = bands_per_variable
        self.num_variables = num_variables
        self.years = list(range(year_range[0], year_range[1]))
        self.max_samples = max_samples

        if variable_names is None:
            self.variable_names = [f"Variable {v}" for v in range(num_variables)]
        else:
            self.variable_names = variable_names

        print(f"Total cells: {len(self.gdf)}")

        self.categories = self._categorize_cells()
        self.profiles = self._extract_all_profiles()

    # ---------------------------------------------------
    # CATEGORIZE CELLS
    # ---------------------------------------------------

    def _categorize_cells(self):

        m = self.gdf

        categories = {
            "Persistent (correct)": (
                m[(m[self.defor_current] == 1) &
                  (m[self.defor_future] == 1) &
                  (m[self.pred_col] == 1)],
                "gold"
            ),
            "New (predicted)": (
                m[(m[self.defor_current] == 0) &
                  (m[self.defor_future] == 1) &
                  (m[self.pred_col] == 1)],
                "green"
            ),
            "New (missed)": (
                m[(m[self.defor_current] == 0) &
                  (m[self.defor_future] == 1) &
                  (m[self.pred_col] == 0)],
                "red"
            ),
            "True negatives": (
                m[(m[self.defor_current] == 0) &
                  (m[self.defor_future] == 0) &
                  (m[self.pred_col] == 0)],
                "blue"
            )
        }

        print("Cell categories:")
        for label, (df, _) in categories.items():
            print(f"  {label}: {len(df)} cells")

        return categories

    # ---------------------------------------------------
    # EXTRACT VARIABLE PROFILES
    # ---------------------------------------------------

    def _extract_profile(self, gdf_subset):
        """
        For each cell, extract mean distance per variable per year.
        Returns dict of {variable_name: array (num_cells, num_years)}
        """
        profiles = {name: [] for name in self.variable_names}

        sample = gdf_subset.head(self.max_samples)

        for _, row in sample.iterrows():
            geom = [mapping(row.geometry)]
            try:
                patch, _ = mask(self.raster, geom, crop=True)
                patch = patch.astype("float32")

                for v, name in enumerate(self.variable_names):
                    yearly_means = []
                    for t in range(self.bands_per_variable):
                        band_idx = v * self.bands_per_variable + t
                        yearly_means.append(patch[band_idx].mean())
                    profiles[name].append(yearly_means)
            except:
                continue

        for name in profiles:
            profiles[name] = np.array(profiles[name])

        return profiles

    def _extract_all_profiles(self):
        """
        Extracts profiles for all categories.
        """
        all_profiles = {}

        for label, (cat_df, color) in self.categories.items():
            if len(cat_df) > 0:
                print(f"Extracting profiles: {label} ({min(len(cat_df), self.max_samples)} cells)...")
                all_profiles[label] = self._extract_profile(cat_df)
            else:
                all_profiles[label] = {name: np.array([]) for name in self.variable_names}

        return all_profiles

    # ---------------------------------------------------
    # PLOT 1: TEMPORAL PROFILES
    # ---------------------------------------------------
    def print_rate_summary(self):
        """
        Compares recent rate of change (last 5 years) versus
        early rate of change (first 5 years) for each category.
        """
        print(f"\n{'='*60}")
        print("RATE OF CHANGE COMPARISON")
        print(f"{'='*60}")

        for label in self.categories:
            print(f"\n{label}:")
            for var_name in self.variable_names:
                prof = self.profiles[label][var_name]
                if len(prof) > 0:
                    yearly_means = prof.mean(axis=0)

                    # Early rate: mean year-over-year change in first 5 years
                    early_deltas = np.diff(yearly_means[:6])
                    early_rate = early_deltas.mean()

                    # Recent rate: mean year-over-year change in last 5 years
                    recent_deltas = np.diff(yearly_means[-6:])
                    recent_rate = recent_deltas.mean()

                    # Overall rate
                    overall_rate = np.diff(yearly_means).mean()

                    print(f"  {var_name}:")
                    print(f"    First 5y:  {early_rate:.2f} per year")
                    print(f"    Last 5y:  {recent_rate:.2f} per year")
                    print(f"    Overall rate: {overall_rate:.2f} per year")
                    print(f"    Accelerating: {'Yes' if abs(recent_rate) > abs(early_rate) else 'No'}")

        print(f"\n{'='*60}\n")

    def plot_temporal_profiles(self):
        """
        Shows how each variable's mean distance evolves over time
        for each cell category.
        """
        fig, axes = plt.subplots(1, self.num_variables, figsize=(6 * self.num_variables, 5))

        if self.num_variables == 1:
            axes = [axes]

        for i, var_name in enumerate(self.variable_names):
            ax = axes[i]

            for label, (_, color) in self.categories.items():
                prof = self.profiles[label][var_name]
                if len(prof) > 0:
                    ax.plot(self.years, prof.mean(axis=0),
                            label=f"{label} (n={len(prof)})",
                            color=color, linewidth=2)

            ax.set_title(var_name)
            ax.set_xlabel("Year")
            ax.set_ylabel("Mean Distance in Pixels (30m)")
            ax.legend(fontsize=8)

        plt.suptitle("Temporal Profile of Predictor Variables by Cell Category", fontsize=14)
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PLOT 2: FINAL YEAR BOXPLOTS
    # ---------------------------------------------------

    def plot_final_year_distances(self):
        """
        Boxplot of each variable's distance in the last year of input,
        compared across cell categories.
        """
        fig, axes = plt.subplots(1, self.num_variables, figsize=(6 * self.num_variables, 5))

        if self.num_variables == 1:
            axes = [axes]

        for i, var_name in enumerate(self.variable_names):
            ax = axes[i]
            data = []
            labels = []

            for label, (_, color) in self.categories.items():
                prof = self.profiles[label][var_name]
                if len(prof) > 0:
                    last_year_vals = prof[:, -1]
                    data.append(last_year_vals)
                    labels.append(label)

            ax.boxplot(data, labels=labels)
            ax.set_title(var_name)
            ax.set_ylabel("Distance (last year)")
            ax.tick_params(axis='x', rotation=15)

        plt.suptitle("Final-Year Distance Distribution by Cell Category", fontsize=14)
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PLOT 3: RATE OF CHANGE
    # ---------------------------------------------------

    def plot_rate_of_change(self):
        """
        Year-over-year change in distance for each variable.
        Negative values = variable approaching the cell.
        """
        colors = {}
        for label, (_, color) in self.categories.items():
            colors[label] = color

        fig, axes = plt.subplots(1, self.num_variables, figsize=(6 * self.num_variables, 5))

        if self.num_variables == 1:
            axes = [axes]

        for i, var_name in enumerate(self.variable_names):
            ax = axes[i]

            for label in self.categories:
                prof = self.profiles[label][var_name]
                if len(prof) > 0:
                    yearly_vals = prof.mean(axis=0)
                    deltas = np.diff(yearly_vals)
                    ax.plot(self.years[1:], deltas,
                            label=f"{label}",
                            color=colors[label], linewidth=2)

            ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax.set_title(var_name)
            ax.set_xlabel("Year")
            ax.set_ylabel("Year-over-Year Change")
            ax.legend(fontsize=8)

        plt.suptitle("Rate of Change in Predictor Variables by Cell Category", fontsize=14)
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PRINT SUMMARY
    # ---------------------------------------------------

    def print_summary(self):
        """
        Prints mean first-year and last-year distances per category.
        """
        print(f"\n{'='*60}")
        print("VARIABLE DIAGNOSTIC SUMMARY")
        print(f"{'='*60}")

        for label in self.categories:
            print(f"\n{label}:")
            for var_name in self.variable_names:
                prof = self.profiles[label][var_name]
                if len(prof) > 0:
                    first_year = prof[:, 0].mean()
                    last_year = prof[:, -1].mean()
                    total_change = last_year - first_year
                    print(f"  {var_name}:")
                    print(f"    First year mean: {first_year:.2f}")
                    print(f"    Last year mean:  {last_year:.2f}")
                    print(f"    Total change:    {total_change:.2f}")

        print(f"\n{'='*60}\n")

    # ---------------------------------------------------
    # RUN ALL
    # ---------------------------------------------------

    def run_full_analysis(self):
        """
        Runs all diagnostic plots and prints summary.
        """
        self.print_summary()
        self.plot_temporal_profiles()
        self.plot_final_year_distances()
        self.plot_rate_of_change()
