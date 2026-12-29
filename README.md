# BrandA marketing mix model (Google Meridian)

A geo-level Bayesian marketing mix model for one brand, built with
[Google Meridian](https://developers.google.com/meridian) and fitted on a Colab T4 GPU.

**The data is synthetic and the media spend is assumed.** This project shows a
modelling workflow and how sensitive its answers are. It is not evidence about
real media performance.

## Main findings

- **TV is the largest media channel in every run, but its size is uncertain.** The
  main model credits it with 8.3% of sales (90% interval 2.1% to 16.2%). Across the
  four models, the estimate ranges from 6.6% to 17.5%.
- **The data says little about the other four channels.** Their estimates stay close
  to the prior assumptions, so they should not be ranked.
- **Good fit does not settle the question.** All four models fit about equally well
  (geo-level R² 0.96) while giving TV very different credit.

## Data

Source: [MMM Weekly Data - Geo:India](https://www.kaggle.com/datasets/subhagatoadak/mmm-weekly-data-geoindia)
on Kaggle, published by `subhagatoadak` under the Apache License 2.0. The original file
and the modified version with assumed spend are in [`data/`](data), with the licence and
a note of the changes.

`synthetic_mmm_weekly_india.csv`: weekly data by geo, brand and SKU, with 11,232 rows.
Filtered to BrandA and aggregated to one row per week and geo: 156 weeks x 8 geos =
1,248 rows.

- Sales and impressions vary by SKU, so they are summed.
- Promotion flags, distribution and external indices repeat on every SKU row, so they
  are taken once. Summing them would triple-count.

## Model

| Choice | Setting | Reason |
|---|---|---|
| KPI | Sales value | Revenue outcome |
| Media | TV, YouTube, Meta, Print, Radio | Instagram is about 99% explained by YouTube and Facebook, so Facebook and Instagram are combined as Meta |
| Controls | Festival index, rainfall index, weighted distribution | Likely to move with both media and sales |
| Non-media treatments | TPR, feature and display flags | Promotions the brand controls |
| Knots | 26, about one every 6 weeks | Tested against 13 and 52 |
| Maximum lag | 8 weeks | Meridian default |
| Saturation | Hill curve with slope 1 | Meridian default, concave |
| Priors, main model | Contribution, Beta(2, 38), mean 5% per channel | The source data has no media spend |

The data has no population figures. Each geo's average share of media exposure is
used as a stand-in.

## Results

### Media contribution, % of sales (posterior mean)

| | 13 knots | **26 knots (main)** | 52 knots | 26 knots, ROI priors and assumed spend |
|---|---|---|---|---|
| TV | 17.5 | **8.3** | 6.6 | 12.9 |
| YouTube | 4.0 | **4.6** | 5.5 | 3.5 |
| Meta | 6.3 | **5.9** | 5.6 | 4.6 |
| Print | 6.4 | **4.2** | 4.4 | 1.4 |
| Radio | 4.8 | **3.5** | 3.5 | 1.0 |
| All media | 39.0 | **26.4** | 25.5 | 23.4 |
| wMAPE by geo | 8.5% | **8.5%** | 8.3% | 8.5% |
| Worst R-hat | 1.020 | **1.013** | 1.099 | 1.016 |

The 13 and 52-knot runs are sensitivity checks with fewer samples.

90% intervals for TV: 9.8 to 25.2 (13 knots), 2.1 to 16.2 (26 knots), 1.3 to 13.6
(52 knots), 2.8 to 25.3 (ROI priors).

### Illustrative ROI

Sales per 1 of **assumed** spend, using Meridian's default ROI priors. This is
revenue, not profit.

| | Prior mean | Posterior mean | 90% interval |
|---|---|---|---|
| TV | 1.68 | 3.44 | 0.74 to 6.74 |
| Meta | 1.81 | 2.08 | 0.38 to 4.74 |
| Print | 1.73 | 1.65 | 0.27 to 4.75 |
| Radio | 1.92 | 1.55 | 0.26 to 4.25 |
| YouTube | 1.87 | 1.38 | 0.29 to 3.20 |
| All media | 1.78 | 2.34 | 1.18 to 3.70 |

The notebook creates the assumed spend columns. Total spend is set at 10% of sales and split using assumed relative costs per 1,000
impressions: TV 90, YouTube 120, Meta 120, Print 250, Radio 50. Typical market rates
could not be used directly, because they would put media spend at about 8 times sales.

## Recommendations for marketers

The data is synthetic and the spend is assumed, so these are lessons about using a
marketing mix model, not advice on real budgets.

1. **Do not move budget on this model alone.** TV leads in every run, but its
   illustrative ROI ranges from 0.74 to 6.74, which includes losing money.
2. **Test TV outside the festival weeks.** Run it in some regions, hold it back in
   others and compare sales. TV is heaviest when festivals lift demand anyway, so a geo
   test is the clearest way to separate the two.
3. **Do not treat the other channels as failures.** YouTube, Meta, Print and Radio
   cannot be ranked here because the data says too little about them. That is different
   from showing they do not work.
4. **Vary channels independently.** YouTube and Instagram rise and fall almost in step,
   so their effects cannot be separated. Stagger their timing or vary them by region.
5. **Record actual spend by channel, week and region.** Without it, ROI depends on
   assumptions.
6. **Ask how much a result changes when the settings change.** TV's contribution ranged
   from 6.6% to 17.5% of sales while model fit barely moved. A good fit does not prove
   that the channel split is right.

## Limitations

- **Spend is assumed.** A different budget would give different ROI figures. These
  results should not be used to set budgets.
- **TV and seasonality overlap.** TV exposure closely follows the festival index
  (within-geo correlation 0.92), which makes the two hard to separate.
- **Priors drive most channel results.** Print falls from 4.2% to 1.4% of sales, and
  Radio from 3.5% to 1.0%, when the priors and spend assumptions change.
- **Fit is measured in-sample.** The accuracy figures come from the data used for
  fitting.
- **There are only 8 geos,** which limits what the model can learn.

Actual spend by channel and a geo experiment on TV outside the festival weeks would
improve the estimates most.

## How to run

1. Open the notebook in Google Colab and select a T4 GPU runtime.
2. Upload `data/synthetic_mmm_weekly_india.csv` to the Files panel.
3. Run the cells in order. The install cell is:

   ```
   !pip install -q --upgrade "google-meridian[colab,and-cuda,schema]"
   ```

The fits save to Colab or Google Drive as `.binpb` files, which can be reloaded with
`meridian_serde.load_meridian(path)`.
