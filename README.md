# Dynamic Pricing Optimization Engine

Learns how demand responds to price, then finds the price that earns the most profit within the limits you set.
Runs on simulated sales, or on your own sales data from a CSV file.

![The web page: a price tag hangs from the profit curve at the best price, 39.87, and an orange line compares a price of 77.50](docs/screenshot.png)

## The web page

```bash
python src/app.py        # then open http://127.0.0.1:8050
```

- **Best price**: shown as a tag on the profit curve, and updated as you change the cost, price range or price sensitivity.
- **Compare a price**: drag the orange line to see the sales and profit at any other price.
- **Your own data**: switch to "My CSV" and choose a file with `price` and `demand` columns.
- **How far to trust it**: demand fit, the score of each model, and for simulated sales the true best price.
- **Real shoppers**: the result of the [study below](#real-data-how-price-sensitive-are-shoppers).

It runs only on your computer and needs nothing beyond `requirements.txt`.

## How it works

1. **Data**: simulates sales with a known price elasticity, or loads a CSV with `price` and `demand` columns.
2. **Demand model** (`src/demand_model.py`): fits a constant-elasticity curve, a straight line and a random forest, and
   keeps the one with the best 5-fold cross-validated R².
3. **Optimizer** (`src/optimizer.py`): searches the whole allowed price range for the highest expected profit:

   ```
   profit(p) = (p - unit_cost) × predicted_demand(p)
   ```

   With `unit_cost` 0, this maximizes revenue.
4. **Elasticity**: estimated with its standard error from the regression `log(demand) = a + b × log(price)`.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/app.py                                       # web page at http://127.0.0.1:8050
python src/main.py --elasticity 2.0 --unit_cost 20      # simulated sales
python src/main.py --data sales.csv --unit_cost 20      # your own sales
```

Options for `main.py`:

| Option | Meaning | Default |
|---|---|---|
| `--data` | CSV with `price` and `demand` columns | simulated sales |
| `--min_price`, `--max_price` | Allowed price range | 10 and 100, or the range seen in `--data` |
| `--unit_cost` | Cost of one unit | 0 |
| `--elasticity`, `--samples` | Settings for simulated sales | 1.4 and 300 |

Results go to `results/` (`optimal_price.json` and charts), and the fitted model to `models/`.

## Accuracy on simulated sales

The simulator's true demand curve is known, so the chosen price can be checked against the true best price
(prices 10 to 100, 300 noisy samples, seed 42):

| Elasticity | Unit cost | True best price | Chosen price |
|---|---|---|---|
| 0.8 | 0 | 100.00 | 100.00 |
| 1.4 | 0 | 10.00 | 10.00 |
| 2.0 | 0 | 10.00 | 10.00 |
| 2.0 | 20 | 40.00 | 39.87 |

With constant elasticity and no cost, the best price always sits at one end of the range (unless elasticity is exactly 1,
when every price earns the same). A unit cost creates a real trade-off: for elasticity `e` above 1 and cost `c`, the best
price is `c × e / (e − 1)`, as long as that is inside the range.

## Real data: how price-sensitive are shoppers?

[`src/elasticity_study.py`](src/elasticity_study.py) uses the [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
data (541,909 records from a UK online shop, December 2010 to December 2011).

In this data, the order size often sets the price: the best-selling product costs £2.95, but £2.55 in bulk. Comparing
units sold with the average price paid therefore measures the discount rules, not how customers react to price. The study
compares that naive estimate with a controlled one, which uses lasting changes in list price, counts orders instead of
units, and removes product and week effects.

| Minimum weeks on sale | Products (with a price change) | Naive elasticity (SE) | Controlled elasticity (SE) | Placebo (SE) |
|---|---|---|---|---|
| 30 | 1187 (228) | −2.11 (0.05) | −0.55 (0.06) | +0.01 (0.04) |
| 40 | 718 (132) | −2.47 (0.06) | **−0.62 (0.07)** | +0.08 (0.06) |
| 45 | 522 (104) | −2.67 (0.08) | −0.61 (0.13) | +0.12 (0.09) |

- The naive estimate overstates price sensitivity about fourfold. Pricing from it would set prices too low.
- The placebo pretends each price change happened 8 weeks early. It finds no clear effect, as it should.
- Most products changed list price only once, so the data supports an overall elasticity but **not** a best price for each
  product. The optimizer is therefore not run on it.
- Weeks without orders are left out, most changes were increases, and the shop chose when to change prices. The
  controlled estimate is better evidence than the naive one, but not proof of cause.

```bash
python src/elasticity_study.py path/to/online_retail.zip
```

Data: Chen, D. (2015). Online Retail. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33 (CC BY 4.0).

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests compare the chosen price with the known best profit over several elasticities, costs and random seeds,
and check that the real-data method recovers a known elasticity.

## Limits

- Price is the only input. Season, promotions, stock and competitors are not modeled, so on real data the estimated
  elasticity is an association, not proof of what a price change would cause.
- With real data, only prices inside the observed range are allowed.
- A result marked `at_price_bound` means the true best price may lie outside the allowed range.
