


import pandas as pd

import numpy as np

from base.Scaler import Scaler


def sigmoid(Z):
    Z = np.asarray(Z, dtype=float)
    with np.errstate(over='ignore'):         # exp(-Z) can overflow to inf for very negative Z: 1/inf = 0 is the right answer
        return 1 / (1 + np.exp(-Z))



# rule : any column in the received data frame will be considered as a feature, except the target column. The target column is the one we want to predict.
class NeuralNetwork:
    """
    One hidden layer of h neurons (h = number of rows of W1):
        Z1 = W1 X^T + B1
        A1 = sigmoid(Z1)
        Yp = (W2 A1 + B2)^T

    Shapes (n = number of features, m = number of samples, h = hidden neurons):
        X  : (m, n)   one row per sample
        W1 : (h, n)
        B1 : (h, 1)
        W2 : (1, h)
        B2 : scalar
        A1 : (h, m)   one column per sample
        Yp : (m, 1)
    """

    def __init__(self, W1, B1, W2, B2):
        self.W1 = np.array(W1, dtype=float)
        self.B1 = np.array(B1, dtype=float).reshape(-1, 1)
        self.W2 = np.array(W2, dtype=float).reshape(1, -1)
        self.B2 = float(B2)
        self.history = []        # J (scaled MSE) at every epoch, filled by batch_gradient_descent

        hidden = self.W1.shape[0]
        assert self.B1.shape == (hidden, 1), f"B1 must be ({hidden}, 1), got {self.B1.shape}"
        assert self.W2.shape == (1, hidden), f"W2 must be (1, {hidden}), got {self.W2.shape}"
        

    def predict(self, df: pd.DataFrame):
        """
        df: RAW DataFrame, one row per house. Must contain every training feature
            (extra columns like 'price' are ignored).
        Returns: (m,) array of predictions in real units.
        """
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")


        scaled = self.scaler.transform(df[self.features])           # raw → scaled ,  # picked by name → always the right order
        
    
        X = scaled.to_numpy(dtype=float)
       
        

        _, Yp_scaled = self._forward(X)             # (m, 1)
        
        return self.scaler.inverse_transform(Yp_scaled.ravel(), self.target_column)  # scaled → raw , (m,) array

    
    
    
    def _forward(self, X: np.ndarray):
        """
        X: scaled inputs, (m, n).
        Returns A1 (h, m), the output of the hidden neurons, and Yp (m, 1), the predictions.
        """
        assert X.ndim == 2 and X.shape[1] == self.W1.shape[1], (
            f"X must be (m, {self.W1.shape[1]}), got {X.shape}"
        )

        Z1 = self.W1 @ X.T + self.B1        # (h, n) @ (n, m) + (h, 1) -> (h, m)
        A1 = sigmoid(Z1)                    # (h, m)
        Yp = (self.W2 @ A1 + self.B2).T     # (1, h) @ (h, m) -> (1, m) -> (m, 1)
        return A1, Yp



    def _build_XY(self , data_frame: pd.DataFrame, target: str):
        """
        data_frame: pandas DataFrame, one row per sample.
        target: name of the column to predict.
        Returns X of shape (m, n) and Y of shape (m, 1).
        ensures that the number of features in the model matches the number of features in the data.
        """
        
        features = [col for col in data_frame.columns if col != target]
            
        data_frame = data_frame.dropna(subset=features + [target])

        X = data_frame[features].to_numpy(dtype=float)          # (m, n)
        Y = data_frame[target].to_numpy(dtype=float).reshape(-1, 1)  # (m, 1)
        
    
        nb_features = X.shape[1]
        
        assert self.W1.shape[1] == nb_features, (f"number of features in the model ({self.W1.shape[1]}) does not match the number of features in the data ({nb_features})")
        
        # pretty print the def of the data set (X,Y)
        print(f"Data set: X shape = {X.shape}, Y shape = {Y.shape}")

        return X, Y
    
    
        
    def _gradient_j(self, X: np.ndarray, Y: np.ndarray):
    
        """
        Gradient of J with respect to each parameter, for all training examples (X, Y).
        X in (m,n) , Y in (m,1)
        Each gradient has the same shape as its parameter.
            grad_J_W1 = dJ/dW1
            grad_J_B1 = dJ/dB1 
            grad_J_W2 = dJ/dW2
            grad_J_B2 = dJ/dB2 
        """
        
        assert X.ndim == 2 , f"X must be 2D, got {X.ndim}D"
        assert X.shape[1] == self.W1.shape[1], f"X must have {self.W1.shape[1]} features, got {X.shape[1]}"
        assert Y.ndim == 2 , f"Y must be 2D, got {Y.ndim}D"
        assert Y.shape[1] == 1, f"Y must have 1 feature, got {Y.shape[1]}"
        
    
        m = X.shape[0]                      # number of samples
        A1, Yp = self._forward(X)           # (h, m), (m, 1)

        D = Yp - Y                          # (m, 1)  the error of each prediction
        L = A1 * (1 - A1) * self.W2.T       # (h, m)  sigmoid'(Z1) * W2^T

        dj_dw1 = (2/m) * L @ (D * X)        # (h, n)
        dj_db1 = (2/m) * L @ D              # (h, 1)
        dj_dw2 = (2/m) * D.T @ A1.T         # (1, h)
        dj_db2 = (2/m) * np.sum(D)          # scalar

        return {
            "W1": dj_dw1,
            "B1": dj_db1,
            "W2": dj_dw2,
            "B2": dj_db2,
        }
       
        
    def _update_parameters(self, grads, learning_rate):
        """Update parameters using the given gradients and learning rate."""
        self.W1 -= learning_rate * grads["W1"]
        self.B1 -= learning_rate * grads["B1"]
        self.W2 -= learning_rate * grads["W2"]
        self.B2 -= learning_rate * grads["B2"]
        
    def batch_gradient_descent(self, X, Y, learning_rate=0.01, epochs=1000):
        """
        Perform batch gradient descent to minimize the cost function J.
        X: input data of shape (m,n)
        Y: target data of shape (m,1)
        learning_rate: step size for parameter updates
        epochs: number of iterations over the entire dataset
        """
        self.history = []
        for epoch in range(epochs):
            _, Yp = self._forward(X)
            self.history.append(float(((Yp - Y) ** 2).mean()))   # J before this update

            grads = self._gradient_j(X, Y)
            self._update_parameters(grads, learning_rate)



    # NumPy does that repetition for you automatically. It's called broadcasting. When you add (2, m) + (2, 1), NumPy sees that the second array has 1 column and reuses that column for all m columns:
    def compute_mse(self, unscaled_df, target:str):
        """
        MSE in real units (e.g. dollars²).
        unscaled_df: raw DataFrame with the training features.
        unscaled_y:  raw target values, one per row of unscaled_df.
        """

        unscaled_y = unscaled_df[target]
        
        Y_pred = self.predict(unscaled_df[self.features])  # (m,)
        mse = ((Y_pred - np.ravel(unscaled_y)) ** 2).mean()
        return mse
    
    
    def fit(self ,data_frame: pd.DataFrame, target: str, learning_rate : float = 0.01 , epochs : int = 1000):
        """
        Fit the neural network to the training data using batch gradient descent.

        learning_rate: step size for parameter updates
        epochs: number of iterations over the entire dataset
        """
        
        scaler = Scaler().fit(data_frame)
        scalled_data_frame = scaler.transform(data_frame)
        
        
        
        self.features = [col for col in data_frame.columns if col != target]
        self.target_column = target
        self.scaler = scaler
        
        X, Y = self._build_XY(scalled_data_frame, target)
    
        print("------------------------------ before training ------------------------------")
        print(f"real RMSE before training: {np.sqrt(self.compute_mse(data_frame , target) )}")
        
        self.batch_gradient_descent(X, Y, learning_rate, epochs)
        
        print("------------------------------ after training ------------------------------")
        print(f"real RMSE after training: {np.sqrt(self.compute_mse(data_frame , target) )}")

        return self


# if __name__ == "__main__":
#     data_set = [([1, 2, 3], 10), ([4, 5, 6], 20)]
#     X, Y = build_XY(data_set)

#     model = NeuralNetwork(
#         W1=np.random.randn(2, 3),
#         B1=np.zeros((2, 1)),
#         W2=np.random.randn(1, 2),
#         B2=0,
#     )
#     print("X shape:", X.shape)
#     print("predictions:", model.predict(X))