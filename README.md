# What is this car worth?

Make, model, year, mileage, power, fuel and gearbox in; the usual asking price in the UK out.

| Tested on 78,408 adverts from sellers the model never saw | Same model and year average | Linear regression | Random forest |
|---|---|---|---|
| Typical (median) error | 11.6% | 9.1% | **6.7%** |
| Within 10% of the asking price | 44.3% | 54.0% | **66.7%** |

## Run it on your computer

You need Python 3.12. In this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app:app --port 8000
```

Then open http://localhost:8000. To train again, run the tests or open the notebook:

```bash
pip install -r requirements-train.txt
python train/train.py            # downloads the data into data/raw
pytest
```

Training downloads about 60 MB and takes about a minute.

## Data

UK used car market, 479,975 AutoTrader adverts of 17 October 2026, collected by KTHESAT, CC BY 4.0:
https://huggingface.co/datasets/KTHESAT/uk-used-car-market-autotrader. 385,110 cars of 254 common models are used.

## Limits

Asking prices, not final prices. For cars older than 2012 the typical error is 17.0%, because the condition is not in the data.

Code: MIT, Jamshid Erkinov. Live: https://jamshidbek-ml.work/car-price
