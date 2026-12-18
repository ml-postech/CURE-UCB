# Rising Multi-Armed Bandits with Known Horizons

**ICLR 2027** · [Project page](https://shinebobo.github.io/CURE-UCB/) · [Paper](https://shinebobo.github.io/CURE-UCB/static/pdfs/cure-ucb.pdf) · [arXiv](https://arxiv.org/abs/2602.10727) · [BibTeX](citation.bib)

## Quick start

Use Python 3.9 or later.

```bash
git clone https://github.com/ml-postech/CURE-UCB.git
cd CURE-UCB
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m cure_ucb
```

Results are saved in `results/`. Run `python -m cure_ucb --help` for more options.

The synthetic benchmarks run out of the box. IMDB and XSum require [separate local inputs](inputs/README.md).

## Citation

```bibtex
@inproceedings{song2027rising,
  title = {Rising Multi-Armed Bandits with Known Horizons},
  author = {Song, Seockbean and Gan, Chenyu and Yoon, Youngsik and
            Wang, Siwei and Chen, Wei and Ok, Jungseul},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```
