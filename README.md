# Anti-resonant transformer experiments

Most transformer blocks use the same feed-forward width, attention head dimensions and residual scale. These experiments vary all three using a deterministic schedule based on the golden ratio. A random schedule asks whether any benefit depends on the particular pattern.

## The seed changed the conclusion

At update 5,000 on modular addition, the structured variant ranged from **0.7% to 98.5%** test accuracy. Looking only at seed 43 would give a very different impression from seed 42.

| Seed | Uniform | Structured | Random |
|---|---:|---:|---:|
| 42 | 80.4% | 0.7% | 24.1% |
| 43 | 0.5% | 98.5% | 23.4% |
| 44 | 3.8% | 38.3% | 19.1% |

[The arithmetic curves](reference/addition.csv) retain every recorded checkpoint. The runs used an eight-layer transformer with width 128 and modulus 97. The endpoint is sensitive to when a run begins to generalize.

## Does the pattern transfer to language modeling?

[The language curves](reference/language.csv) cover two seeds through update 2,500. The structured model finished at validation perplexities of 195.26 and 197.60, compared with 199.06 and 197.25 for the uniform baseline. The ordering reversed between seeds. Two runs leave the effect unresolved.

### Run the arithmetic experiment

```sh
python -m pip install -r requirements.txt
python art_quick_test.py
```

[art_quick_test.py](art_quick_test.py) generates the arithmetic data locally. [art_orin.py](art_orin.py) is a separate language-modeling runner with tokenizer and dataset downloads. Its current default schedule runs longer than the stored curves. Check the selected corpus and training budget before comparing runs.
