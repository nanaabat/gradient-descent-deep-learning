# Gradient descent, from a Udacity lab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nanaabat/gradient-descent-deep-learning/blob/master/GradientDescent.ipynb)

This repository is Nana Aba Turkson's coursework from Udacity's [Deep Learning Nanodegree](https://www.udacity.com/course/deep-learning-nanodegree--nd101). The notebook is the "Implementing the Gradient Descent Algorithm" lab in the Introduction to Neural Networks lesson of the public PyTorch course materials ([`intro-neural-networks/gradient-descent`](https://github.com/udacity/deep-learning-v2-pytorch/tree/master/intro-neural-networks/gradient-descent)). The first commit is from December 2018.

The model is one logistic unit: two weights and a bias, trained from scratch to draw a straight boundary between two classes. The same course later stacks that unit into neural networks. The repository name follows the course. This file itself fits a single unit.

Udacity wrote the plot helpers, the training loop, the formulas in the lab text, and `data.csv` (MIT License; see [NOTICE](NOTICE)). The assignment was to fill in the sigmoid, the prediction, the log-loss error, and the weight update. Those four functions are the submitted work.

## What gradient descent is doing

Each example is a point `(x₁, x₂)` with a label `y` that is either 0 or 1. The file has 100 points, 50 of each label, with both coordinates lying roughly between 0 and 1. The columns are unnamed. This is a separate file from the student-admissions table (GRE, GPA, school rank) in the next exercise of the same lesson.

The fit starts from a guess. The notebook draws the two weights from a normal distribution with scale `1/√2`, using `np.random.seed(44)`, and sets the bias to 0. For every point it predicts a probability, measures how wrong that probability is, and takes a small step that reduces the error. One pass through all 100 rows, in the order they appear in `data.csv`, is an epoch. The lab runs 100 epochs with learning rate `α = 0.01`.

The learning rate is the step length. These fixed settings make the training error fall at every logged epoch.

## Key equations

A point gets a score from a weighted sum plus a bias:

$$z = w_1 x_1 + w_2 x_2 + b$$

The sigmoid turns that score into a probability between 0 and 1:

$$\hat{y} = \sigma(z) = \frac{1}{1+e^{-z}}$$

The predicted class is 1 when `ŷ > 0.5`. That is the same set of points as `z = 0`, which is the straight line

$$x_2 = -\frac{w_1}{w_2} x_1 - \frac{b}{w_2}.$$

`display` in the notebook plots that line.

The error on one point is the log loss (binary cross-entropy). A confident correct probability costs almost nothing. A confident wrong one costs a lot:

$$\mathrm{Error}(y, \hat{y}) = -\, y \log(\hat{y}) - (1-y)\log(1-\hat{y})$$

The number the notebook prints as train loss is the mean of this error over the 100 points.

For the sigmoid and this error, the slope of the error with respect to the score is `ŷ − y`. Walking downhill, one point at a time, gives the lab's update. `α` is the learning rate:

$$w_i \leftarrow w_i + \alpha (y - \hat{y})\, x_i$$

$$b \leftarrow b + \alpha (y - \hat{y})$$

The plus sign is the downhill direction, because `(y − ŷ)` is the negative of the slope. When the label is 1 and the probability is too small, the step raises the score. When the label is 0 and the probability is too large, the step lowers it.

## What the notebook does

`GradientDescent.ipynb` follows the lab:

1. **Plot helpers.** `plot_points` draws label 0 in blue and label 1 in red. The starter code names those groups rejected and admitted. `display` draws `x₂ = m x₁ + b`.
2. **Data.** `data.csv` has no header. Columns are `x₁`, `x₂`, and `y`. A checkout of this repository already contains the file. Colab loads the notebook alone, so the data cell downloads `data.csv` when it is not in the working directory.
3. **Coursework.** `sigmoid`, `output_formula`, `error_formula`, and `update_weights` are the four formulas above.
4. **Training.** `train` runs the update for 100 epochs. Every 10th loop index it prints the mean log loss and the accuracy on these same 100 points. Called with `graph_lines=True`, it stores a boundary line every epoch.
5. **Figures.** The last boundary is black. Earlier boundaries are green and dashed. A second figure is the training error against epoch.

## Result of a real run

The figure below is that training run, with the notebook's seed, step size, and epoch count: `np.random.seed(44)`, `learnrate = 0.01`, `epochs = 100`. Libraries: NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, on Python 3.12.

![Decision boundary and training error from the lab run](images/gradient-descent-result.png)

Logged lines from `train` (the loop index is what the notebook prints as the epoch):

| Epoch | Mean log loss | Accuracy on the 100 training points |
| ---: | ---: | ---: |
| 0 | 0.713585 | 0.40 |
| 10 | 0.622584 | 0.59 |
| 20 | 0.554874 | 0.74 |
| 30 | 0.501606 | 0.84 |
| 40 | 0.459333 | 0.86 |
| 50 | 0.425255 | 0.93 |
| 60 | 0.397346 | 0.93 |
| 70 | 0.374147 | 0.93 |
| 80 | 0.354600 | 0.94 |
| 90 | 0.337927 | 0.94 |

After the loop finishes, the mean log loss is 0.3249 and the training accuracy is still 0.94. The weights are about `w₁ = −3.673`, `w₂ = −3.020`, and `b = 3.280`, so the black line is about `x₂ = −1.216 x₁ + 1.086`.

The green lines swing onto that boundary as the epochs pass, and the error curve drops, then flattens. A straight cut leaves a handful of points on the wrong side, so the loss stays near 0.32. Accuracy in the table is the share of these 100 training points classified correctly. The lab has no held-out test set.

## Setup

Python 3.10 or newer. This notebook was run on Python 3.12 with the pins in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt notebook
jupyter notebook GradientDescent.ipynb
```

On Windows, activate with `.venv\Scripts\activate`.

Start Jupyter from the repository root so `pd.read_csv('data.csv')` resolves the file next to the notebook.

### Colab

The badge at the top opens `GradientDescent.ipynb` from the `master` branch. Colab already has NumPy, pandas, and Matplotlib, so `requirements.txt` is only for a local environment. Because the badge imports the notebook without the rest of the repository, the data cell downloads `data.csv` when the file is absent. It tries this repository first, then Udacity's public copy of the same lab file.

## Files

| File | Role |
| --- | --- |
| `GradientDescent.ipynb` | The lab, with the four functions filled in |
| `data.csv` | 100 rows: `x₁`, `x₂`, `y` |
| `requirements.txt` | NumPy, pandas, and Matplotlib versions this run used |
| `images/gradient-descent-result.png` | Boundary and error curve from that run |
| `NOTICE` | Udacity copyright and MIT license for the lab starter and data |

## Contributing

Issues and pull requests are welcome when they keep the lab runnable or the explanation accurate: a failure on a current NumPy, pandas, or Matplotlib release, a mistake in the equations, or a setup step that does not work.

Leave the handwritten update in `update_weights`. The assignment is to take that step yourself. Replacing it with scikit-learn or PyTorch would turn the notebook into a different project.

Before a pull request, run the notebook from a clean environment:

```bash
pip install -r requirements.txt notebook
jupyter nbconvert --execute --to notebook --inplace GradientDescent.ipynb
```

Keep the change focused. Describe a fork as personal coursework. Udacity publishes the official lesson in [`udacity/deep-learning-v2-pytorch`](https://github.com/udacity/deep-learning-v2-pytorch).

## Attribution

Lab starter, formulas, training loop, plot helpers, and `data.csv`: Udacity, [deep-learning-v2-pytorch / intro-neural-networks / gradient-descent](https://github.com/udacity/deep-learning-v2-pytorch/tree/master/intro-neural-networks/gradient-descent), copyright Udacity, [MIT License](https://github.com/udacity/deep-learning-v2-pytorch/blob/master/LICENSE).

`sigmoid`, `output_formula`, `error_formula`, and `update_weights`: Nana Aba Turkson.
