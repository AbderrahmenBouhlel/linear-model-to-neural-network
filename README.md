# From the linear model to a simple neural network

A course and its code. The slides build the math step by step, and the Python files implement the same formulas from scratch, bit by bit, with NumPy and pandas.

- **Linear regression model**
- **Neural network model** (one hidden layer, sigmoid)

Both are used on the California housing dataset. scikit-learn is only used to download that dataset.

## The folder

```
multi_variable_regression/
├── Linear_model_to_neural_network_v3.pptx   the course
├── train.ipynb                              both models on California housing
├── LinearRegression/
│   └── linear_regression.py                 LinearModel
├── NeuralNetwork/
│   └── neural_network.py                    sigmoid, NeuralNetwork
├── base/
│   └── Scaler.py                            Scaler, used by both models
└── houses.csv                               small table: size, rooms, distance, price (not used in the notebook)
```

Keep the slides in this folder: their links point to the files next to them.

## From the course to the code

The formulas and the code of a topic are on the same slide.

| Chapter | Slides | Code |
|---|---|---|
| 1. Linear model | 3 | [`LinearModel._forward_pass`](LinearRegression/linear_regression.py) |
| 2. Neural network | 4 to 7 | Slide 5: [`sigmoid`, `NeuralNetwork._forward`](NeuralNetwork/neural_network.py) |
| 3. House pricing | 8 to 11 | Slide 10: [`NeuralNetwork._gradient_j`](NeuralNetwork/neural_network.py)<br>Slide 11: [`NeuralNetwork.batch_gradient_descent`, `_update_parameters`](NeuralNetwork/neural_network.py) |
| 4. High features | 12 to 15 | Slide 14: [`Scaler.fit`, `Scaler.transform`](base/Scaler.py)<br>Slide 15: [`NeuralNetwork.predict`](NeuralNetwork/neural_network.py), [`Scaler.inverse_transform`](base/Scaler.py) |
| 5. Performance | 16 | |
| 6. Implementation | 17 and 18 | [`train.ipynb`](train.ipynb) |
| Annexes 1 to 5 | 19 to 24 | |

## Run it

```
pip install numpy pandas scikit-learn notebook
jupyter notebook train.ipynb
```

Open the notebook from this folder, because it imports the models from the folders next to it. The first run downloads the dataset.

## Use the models on another table

```python
import numpy as np
import pandas as pd
from LinearRegression.linear_regression import LinearModel
from NeuralNetwork.neural_network import NeuralNetwork

df = pd.read_csv("houses.csv")
n = df.shape[1] - 1          # number of features

linear_model = LinearModel(np.zeros(n), 0)
linear_model.fit(df, target="price")

neural_model = NeuralNetwork(
    W1=np.random.randn(2, n),
    B1=np.zeros((2, 1)),
    W2=np.random.randn(1, 2),
    B2=0,
)
neural_model.fit(df, target="price", learning_rate=0.05, epochs=20000)

print(linear_model.predict(df))
print(neural_model.predict(df))
```

- Every column except the target is a feature, and all columns must be numbers.
- Give the raw table: `fit` standardizes it, and `predict` returns real units.
- `LinearModel.fit` uses the normal equation by default. For gradient descent, pass `method="gradient"`.

## Results

Both models are trained on the same 80% of the California housing rows and tested on the other 20%. RMSE is in units of $100,000.

| Model | RMSE train | RMSE test |
|---|---|---|
| Linear regression | 0.7192 | 0.7451 |
| Neural network (2 hidden values, 2000 epochs) | 0.6665 | 0.6913 |

The neural network starts from random weights, so its numbers change a little from one run to the next.
