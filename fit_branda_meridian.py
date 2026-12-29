"""Geo-level Meridian MMM for BrandA: aggregate, check, fit, save. Colab T4 GPU.

No media spend or population is in the CSV. Until you fill in SPEND_PER_1000,
use channel contributions only: ROI, mROI, CPIK and budget optimisation are
meaningless. See the settings below.
"""

import os

import jax
import numpy as np
import pandas as pd

from meridian import backend
from meridian.analysis import analyzer
from meridian.data.data_frame_input_data_builder import DataFrameInputDataBuilder
from meridian.model import prior_distribution
from meridian.model import spec
from meridian.model.eda import meridian_eda
from meridian.model.model import Meridian
from meridian.schema.serde import meridian_serde

tfd = backend.tfd

# ----------------------------------------------------------------- settings ---
DATA_PATH = "synthetic_mmm_weekly_india.csv"
OUTPUT_DIR = "model_build"
QUICK_TEST = False  # True: a short run to check the setup first
BRAND = "BrandA"
SEED = 1

# Channel -> source columns (summed). Instagram is ~99% explained by YouTube +
# Facebook in this file, so it cannot be estimated separately.
CHANNELS = {
    "TV": ["TV_Impressions"],
    "YouTube": ["YouTube_Impressions"],
    "Meta": ["Facebook_Impressions", "Instagram_Impressions"],
    "Print": ["Print_Readership"],
    "Radio": ["Radio_Listenership"],
}
CONTROLS = ["Festival_Index", "Rainfall_Index", "Weighted_Distribution"]
NON_MEDIA_TREATMENTS = ["TPR_Flag", "Feature_Flag", "Display_Flag"]

# Cost per 1,000 impressions / readers / listeners, in the currency of
# Sales_Value. None = unknown: exposure stands in for spend, because Meridian
# requires a spend array, and contribution priors (which ignore spend) are used.
# Fill in every channel, e.g. {"TV": ..., "YouTube": ..., ...}, to use ROI priors.
SPEND_PER_1000 = None

# Real population (or target audience) per geo, e.g. {"NORTH": ..., ...}.
# None = use an index of each geo's average share of media exposure. Only the
# relative sizes matter.
POPULATION = None

KNOTS = 26  # one knot every ~6 weeks
MAX_LAG = 8  # weeks
# Prior on each channel's share of total sales: mean 5%, 95th percentile ~12%.
CONTRIBUTION_PRIOR = (2.0, 38.0)  # Beta(a, b)


# --------------------------------------------------------------------- data ---
def load_week_geo(path: str) -> pd.DataFrame:
    """Filters to BRAND and returns one row per (Week, Geo)."""
    raw = pd.read_csv(path)
    df = raw[raw["Brand"] == BRAND].copy()
    if df.empty:
        raise ValueError(f"No rows for {BRAND}; found {sorted(raw['Brand'].unique())}")
    df["Week"] = pd.to_datetime(df["Week"]).dt.strftime("%Y-%m-%d")

    keys = ["Week", "Geo"]
    exposure = [c for cols in CHANNELS.values() for c in cols]
    # These vary by SKU, so they add up. Everything else is a (Week, Geo) value
    # repeated on each SKU row, so summing it would triple-count.
    summed = ["Sales_Units", "Sales_Value"] + exposure
    repeated = CONTROLS + NON_MEDIA_TREATMENTS

    varying = df.groupby(keys)[repeated].nunique().max()
    if (varying > 1).any():
        raise ValueError(f"Not constant within (Week, Geo): {list(varying[varying > 1].index)}")

    agg = {c: "sum" for c in summed} | {c: "first" for c in repeated}
    out = df.groupby(keys, as_index=False).agg(agg).sort_values(["Geo", "Week"])

    if out.isna().any().any():
        raise ValueError("Missing values after aggregation")
    if len(out) != out["Week"].nunique() * out["Geo"].nunique():
        raise ValueError("Panel is not balanced: some (Week, Geo) rows are missing")

    for channel, cols in CHANNELS.items():
        out[f"{channel}_exposure"] = out[cols].sum(axis=1)
        rate = SPEND_PER_1000[channel] / 1000 if SPEND_PER_1000 else 1.0
        out[f"{channel}_spend"] = out[f"{channel}_exposure"] * rate

    if POPULATION:
        out["population"] = out["Geo"].map(POPULATION).astype(float)
        if out["population"].isna().any():
            raise ValueError("POPULATION is missing at least one geo")
    else:
        totals = out.groupby("Geo")[[f"{c}_exposure" for c in CHANNELS]].sum()
        index = (totals / totals.sum()).mean(axis=1)
        out["population"] = out["Geo"].map(index / index.mean() * 1_000_000)
    return out.reset_index(drop=True)


def build_input_data(df: pd.DataFrame):
    channels = list(CHANNELS)
    ids = dict(time_col="Week", geo_col="Geo")
    return (
        DataFrameInputDataBuilder(kpi_type="revenue")
        .with_kpi(df, kpi_col="Sales_Value", **ids)
        .with_population(df, population_col="population", geo_col="Geo")
        .with_controls(df, control_cols=CONTROLS, **ids)
        .with_non_media_treatments(
            df, non_media_treatment_cols=NON_MEDIA_TREATMENTS, **ids
        )
        .with_media(
            df,
            media_cols=[f"{c}_exposure" for c in channels],
            media_spend_cols=[f"{c}_spend" for c in channels],
            media_channels=channels,
            **ids,
        )
        .build()
    )


# -------------------------------------------------------------------- model ---
def build_model(input_data, knots: int) -> Meridian:
    if SPEND_PER_1000:
        prior, prior_type = prior_distribution.PriorDistribution(), "roi"
    else:
        # Custom priors must match the backend precision (float64 by default).
        a, b = (backend.np_float_dtype(x) for x in CONTRIBUTION_PRIOR)
        prior = prior_distribution.PriorDistribution(
            contribution_m=tfd.Beta(a, b, name="contribution_m")
        )
        prior_type = "contribution"
    # Not listed = Meridian defaults, including concave Hill curves (slope = 1).
    model_spec = spec.ModelSpec(
        prior=prior,
        media_prior_type=prior_type,
        knots=knots,
        max_lag=MAX_LAG,
    )
    return Meridian(input_data=input_data, model_spec=model_spec)


def report(mmm: Meridian, out_dir: str) -> None:
    """Prints convergence, fit and channel contribution with prior vs posterior."""
    an = analyzer.Analyzer(model_context=mmm.model_context, inference_data=mmm.inference_data)
    rhat = {k: float(np.nanmax(v)) for k, v in an.get_rhat().items() if np.isfinite(v).any()}
    worst = max(rhat, key=rhat.get)
    print(f"\nWorst R-hat: {rhat[worst]:.3f} ({worst}); aim for < 1.2, ideally < 1.05")
    print("\nFit:\n", an.predictive_accuracy().to_dataframe().to_string())

    pct = an.summary_metrics()["pct_of_contribution"].to_dataframe().reset_index()
    pct = pct[pct["metric"].isin(["mean", "ci_lo", "ci_hi"])]
    table = pct.pivot_table(
        index="channel", columns=["distribution", "metric"], values="pct_of_contribution"
    )
    table.columns = ["_".join(c) for c in table.columns]
    table.to_csv(os.path.join(out_dir, "channel_contribution.csv"))
    print("\nMedia contribution, % of sales:\n", table.round(2).to_string())


def main() -> Meridian:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Devices:", jax.devices())
    if jax.default_backend() != "gpu":
        print("WARNING: no GPU found. Runtime > Change runtime type > T4 GPU.")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Upload {DATA_PATH} using the Files panel on the left")
    df = load_week_geo(DATA_PATH)
    df.to_csv(os.path.join(OUTPUT_DIR, "branda_week_geo.csv"), index=False)
    print(f"{BRAND}: {len(df)} rows = {df['Week'].nunique()} weeks x {df['Geo'].nunique()} geos")
    if not SPEND_PER_1000:
        print("NOTE: no spend supplied. Ignore any ROI, mROI, CPIK or optimiser output.")

    mmm = build_model(build_input_data(df), KNOTS)
    mmm.sample_prior(100 if QUICK_TEST else 500, seed=SEED)
    meridian_eda.MeridianEDA(mmm).generate_and_save_report("eda.html", OUTPUT_DIR)

    if QUICK_TEST:
        mmm.sample_posterior(n_chains=2, n_adapt=100, n_burnin=50, n_keep=50, seed=SEED)
    else:
        # Two sequential batches of chains keep GPU memory use down on a T4.
        mmm.sample_posterior(
            n_chains=[4, 4], n_adapt=1000, n_burnin=500, n_keep=1000, seed=SEED
        )

    # Save before reporting so a reporting error can never cost you the fit.
    path = os.path.join(OUTPUT_DIR, "meridian_model.binpb")
    meridian_serde.save_meridian(mmm, path)
    print(f"Saved {path}")
    report(mmm, OUTPUT_DIR)
    return mmm


if __name__ == "__main__":
    mmm = main()
