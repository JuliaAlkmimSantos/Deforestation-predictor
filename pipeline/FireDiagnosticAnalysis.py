import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd


class FireDiagnosticAnalysis:
    """
    Diagnostic analysis to show that missed deforestation cells
    had fire activity the model couldn't see.
    """

    def __init__(
    self,
    predictions_path,
    fire_counts_path,
    truth_2022_path=None,
    truth_2023_path=None,
    defor_current_col="defor_2022",
    defor_future_col="defor_2023",
    pred_col="pred_defor",
    prob_col="prob_defor",
    year_range=(2001, 2023)
):
        # Load predictions
        preds = gpd.read_file(predictions_path)
        print(f"Predictions columns: {preds.columns.tolist()}")

        # Check what's missing and merge only what's needed

        if truth_2022_path is not None:
            truth_2022 = gpd.read_file(truth_2022_path)
            if defor_current_col in preds.columns:
                preds = preds.drop(columns=[defor_current_col])
            preds = preds.merge(
                truth_2022[['grid_id', defor_current_col]],
                on='grid_id', how='inner'  # inner join like EE
            )
            print(f"Merged {defor_current_col} from truth_2022_path ({len(preds)} cells after join)")
        elif defor_current_col not in preds.columns:
            raise ValueError(f"'{defor_current_col}' not in predictions. Provide truth_2022_path.")

        if truth_2023_path is not None:
            truth_2023 = gpd.read_file(truth_2023_path)
            if defor_future_col in preds.columns:
                preds = preds.drop(columns=[defor_future_col])
            preds = preds.merge(
                truth_2023[['grid_id', defor_future_col]],
                on='grid_id', how='inner'  # inner join like EE
            )
            print(f"Merged {defor_future_col} from truth_2023_path ({len(preds)} cells after join)")
        elif defor_future_col not in preds.columns:
            raise ValueError(f"'{defor_future_col}' not in predictions. Provide truth_2023_path.")

        # --- CLEAN DEFOR NULLS IN PREDICTIONS ---


        preds = preds.dropna(subset=[defor_current_col, defor_future_col])

        self.gdf = preds

        # Load fire counts
        self.fire_df = pd.read_csv(fire_counts_path)

        self.defor_current = defor_current_col
        self.defor_future = defor_future_col
        self.pred_col = pred_col
        self.prob_col = prob_col
        self.years = list(range(year_range[0], year_range[1]))
        self.fire_cols = [f'fire_{y}' for y in self.years]

        # Merge fire data
        self.merged = self.gdf.merge(
            self.fire_df[['grid_id'] + self.fire_cols],
            on='grid_id', how='left'
        )
        self.merged[self.fire_cols] = self.merged[self.fire_cols].fillna(0)

        # Verify
        print(f"\nTotal cells: {len(self.merged)}")
        print(f"Cells with {defor_current_col}: {self.merged[defor_current_col].notna().sum()}")
        print(f"Cells with {defor_future_col}: {self.merged[defor_future_col].notna().sum()}")
        print(f"Cells with fire data: {(self.merged[self.fire_cols].sum(axis=1) > 0).sum()}")

        # Categorize cells
        self.categories = self._categorize_cells()

    # ---------------------------------------------------
    # CATEGORIZE CELLS
    # ---------------------------------------------------

    def _categorize_cells(self):

        m = self.merged

        persistent_correct = m[
            (m[self.defor_current] == 1) &
            (m[self.defor_future] == 1) &
            (m[self.pred_col] == 1)
        ]

        new_predicted = m[
            (m[self.defor_current] == 0) &
            (m[self.defor_future] == 1) &
            (m[self.pred_col] == 1)
        ]

        new_missed = m[
            (m[self.defor_current] == 0) &
            (m[self.defor_future] == 1) &
            (m[self.pred_col] == 0)
        ]

        true_negatives = m[
            (m[self.defor_current] == 0) &
            (m[self.defor_future] == 0) &
            (m[self.pred_col] == 0)
        ]

        categories = {
            "Persistent (correct)": (persistent_correct, "gold"),
            "New (predicted)": (new_predicted, "green"),
            "New (missed)": (new_missed, "red"),
            "True negatives": (true_negatives, "blue")
        }

        print("Cell categories:")
        for label, (df, _) in categories.items():
            print(f"  {label}: {len(df)} cells")

        return categories

    # ---------------------------------------------------
    # PLOT 1: FIRE OVER TIME
    # ---------------------------------------------------

    def plot_fire_over_time(self):
        """
        Shows mean fire detections per cell per year for each category.
        Reveals whether missed cells had increasing fire before deforestation.
        """

        fig, ax = plt.subplots(figsize=(12, 6))

        for label, (cat_df, color) in self.categories.items():
            if len(cat_df) > 0:
                means = cat_df[self.fire_cols].mean()
                ax.plot(self.years, means.values,
                        label=f"{label} (n={len(cat_df)})",
                        color=color, linewidth=2)

        ax.set_xlabel("Year")
        ax.set_ylabel("Mean Burned Pixels per Cell (30m)")
        ax.set_title("Fire Scar Activity Over Time by Cell Category")
        ax.legend()
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PLOT 2: RECENT FIRE (3 YEARS BEFORE)
    # ---------------------------------------------------

    def plot_recent_fire(self, lookback=3):
        """
        Boxplot of fire activity in the years immediately before
        the deforestation classification year.
        """

        recent_cols = self.fire_cols[-lookback:]
        recent_years = self.years[-lookback:]

        fig, ax = plt.subplots(figsize=(10, 6))

        data = []
        labels = []

        for label, (cat_df, color) in self.categories.items():
            if len(cat_df) > 0:
                total_recent = cat_df[recent_cols].sum(axis=1)
                data.append(total_recent.values)
                labels.append(label)

        ax.boxplot(data, labels=labels)
        ax.set_ylabel(f"Total Burned Pixels ({recent_years[0]}-{recent_years[-1]})")
        ax.set_title(f"Fire Scars in the {lookback} Years Before Deforestation Classification")
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PLOT 3: PERCENTAGE WITH ANY FIRE
    # ---------------------------------------------------

    def plot_fire_percentage(self, lookback=3):
        """
        Bar chart showing what percentage of cells in each category
        had any fire activity in the recent period.
        """

        recent_cols = self.fire_cols[-lookback:]
        recent_years = self.years[-lookback:]

        fig, ax = plt.subplots(figsize=(8, 5))

        cat_labels = []
        pct_values = []
        bar_colors = []

        for label, (cat_df, color) in self.categories.items():
            if len(cat_df) > 0:
                had_fire = (cat_df[recent_cols].sum(axis=1) > 0).mean() * 100
                cat_labels.append(label)
                pct_values.append(had_fire)
                bar_colors.append(color)

        ax.bar(cat_labels, pct_values, color=bar_colors)
        ax.set_ylabel(f"% of Cells with Fire ({recent_years[0]}-{recent_years[-1]})")
        ax.set_title("Proportion of Cells with Pre-Deforestation Fire Activity")
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PLOT 4: CUMULATIVE FIRE HISTORY
    # ---------------------------------------------------

    def plot_cumulative_fire(self):
        """
        Cumulative fire over all years, showing total fire exposure
        per category. Reveals long-term degradation patterns.
        """

        fig, ax = plt.subplots(figsize=(12, 6))

        for label, (cat_df, color) in self.categories.items():
            if len(cat_df) > 0:
                cumulative = cat_df[self.fire_cols].mean().cumsum()
                ax.plot(self.years, cumulative.values,
                        label=f"{label} (n={len(cat_df)})",
                        color=color, linewidth=2)

        ax.set_xlabel("Year")
        ax.set_ylabel("Cumulative Mean Burned Pixels per Cell")
        ax.set_title("Cumulative Fire Exposure by Cell Category")
        ax.legend()
        plt.tight_layout()
        plt.show()

    def plot_fire_over_time_zoomed(self):
        """
        Same plot but excluding persistent cells to show
        the difference between missed and true negatives.
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        for label, (cat_df, color) in self.categories.items():
            if label == "Persistent (correct)":
                continue  # skip to fix the scale
            if len(cat_df) > 0:
                means = cat_df[self.fire_cols].mean()
                ax.plot(self.years, means.values,
                        label=f"{label} (n={len(cat_df)})",
                        color=color, linewidth=2)

        ax.set_xlabel("Year")
        ax.set_ylabel("Mean Burned Pixels per Cell (30m)")
        ax.set_title("Fire Scar Activity: New Deforestation vs True Negatives")
        ax.legend()
        plt.tight_layout()
        plt.show()

    # ---------------------------------------------------
    # PRINT SUMMARY STATISTICS
    # ---------------------------------------------------

    def print_summary(self, lookback=3):
        """
        Prints fire statistics for each category.
        """

        recent_cols = self.fire_cols[-lookback:]
        recent_years = self.years[-lookback:]

        print(f"\n{'='*60}")
        print(f"FIRE DIAGNOSTIC SUMMARY ({recent_years[0]}-{recent_years[-1]})")
        print(f"{'='*60}")

        for label, (cat_df, color) in self.categories.items():
            if len(cat_df) > 0:
                recent_total = cat_df[recent_cols].sum(axis=1)
                all_total = cat_df[self.fire_cols].sum(axis=1)

                pct_recent = (recent_total > 0).mean() * 100
                pct_ever = (all_total > 0).mean() * 100
                mean_recent = recent_total.mean()
                mean_all = all_total.mean()

                print(f"\n{label} ({len(cat_df)} cells):")
                print(f"  Recent fire ({recent_years[0]}-{recent_years[-1]}):")
                print(f"    {pct_recent:.1f}% had fire")
                print(f"    Mean burned pixels: {mean_recent:.1f}")
                print(f"  All years ({self.years[0]}-{self.years[-1]}):")
                print(f"    {pct_ever:.1f}% had fire at any point")
                print(f"    Mean total burned pixels: {mean_all:.1f}")

        print(f"\n{'='*60}\n")

    # ---------------------------------------------------
    # RUN ALL
    # ---------------------------------------------------

    def run_full_analysis(self, lookback=3):
        """
        Runs all diagnostic plots and prints summary.
        """

        self.print_summary(lookback=lookback)
        self.plot_fire_over_time()
        self.plot_recent_fire(lookback=lookback)
        self.plot_fire_percentage(lookback=lookback)
        self.plot_cumulative_fire()
