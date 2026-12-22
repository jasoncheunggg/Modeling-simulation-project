# Can one trader crash a market?

We simulate one seller and 1,000 leveraged traders. In our baseline model,
a sale of 0.10 units drops the price by 9.52%. Forced sales push the loss to 24.50%.

We compare simulated prices with historical Bitcoin prices. All trades and
liquidations are simulated.

## Run the experiments

```bash
python -m pip install -r requirements.txt
python fetch_marks.py
python -c "from fetch_marks import fetch; [fetch(m, 2026) for m in range(1, 4)]"
python -m unittest
python extensions.py
python verify_extensions.py
python single_seller.py
```

See [extended](extended/) for the new results and [results](results/) for
the original runs. [Market comparison](market_comparison.md) explains the Bitcoin replay.
