from base.Scaler import Scaler

import numpy as np

import pandas as pd




class LinearModel:
    
    def __init__(self , W, B):
        self.W = np.array(W, dtype=float).reshape(-1, 1)    # always (n, 1)
        self.B = float(B)
        
    def predict(self, df: pd.DataFrame):
        """
        df: RAW DataFrame, one row per sample, containing every training feature
            (extra columns, such as the target, are ignored).
        Returns: (m,) array of predictions in real units.
        """
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        scaled = self.scaler.transform(df[self.features])     # pick by name, in training order, then scale
        X = scaled.to_numpy(dtype=float)                      # (m, n)

        Yp_scaled = self._forward_pass(X).ravel()             # (m, 1) → (m,)

        return self.scaler.inverse_transform(Yp_scaled, self.target_column)   # back to real units
    
    
    # optimize model using : normal equation method
    def solve_normal_equation(self, X, Y):
        m = X.shape[0]
        X_aug = np.hstack([np.ones((m, 1)), X])          # (m, n+1): ones on the LEFT

        theta = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ Y)   # (n+1, 1)

        self.B = theta[0, 0]                              # first entry → the bias
        self.W = theta[1:]                                # the rest → (n, 1)



    def batch_gradient_descent(self, X, Y, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        for i in range(max_iterations):
            #1 compute back propagation 
            
            grad_w, grad_b = self._compute_gradient_J(X, Y)
            
            # update paramters
            self.W = self.W - learning_rate * grad_w
            self.B = self.B - learning_rate * grad_b
            
            
            grad_norm = np.sqrt(np.sum(grad_w ** 2) + grad_b ** 2)
            if grad_norm < tolerance:
                print(f"Converged after {i + 1} iterations")
                break
    


    # recieve X (m,n)  retrun  Yp in (m,1)  the prediction of each input
    def _forward_pass(self, X:np.ndarray):
        assert X.ndim == 2 and X.shape[1] == self.W.shape[0], (
            f"X must be (m, {self.W.shape[0]}), got {X.shape}"
        )
        return (X @ self.W + self.B)   # (m, n) @ (n, 1) → (m, 1)
    
    
    # compute the gradient of the loss function (dj/dw1 , dj/dw2 , dj/dw3, ... , dj/dwN  ; dj/db) 
    def _compute_gradient_J(self , X: np.ndarray , Y: np.ndarray):
        D = self._forward_pass(X) - Y          # (m, 1)
        m = X.shape[0]  # number of samples
        
        return (2/m) * X.T @ D , (2/m) * D.sum()
        
        
        
    def _build_XY(self , data_frame: pd.DataFrame):
        """
        data_frame: pandas DataFrame, one row per sample.
        target: name of the column to predict.
        Returns X of shape (m,n+1) and Y of shape (m,1).
        ensures that the number of features in the model matches the number of features in the data.
        """
        features =self.features
        target = self.target_column
        
        data_frame = data_frame.dropna(subset=features + [target])

        X = data_frame[features].to_numpy(dtype=float)          # (m, n)
        Y = data_frame[target].to_numpy(dtype=float).reshape(-1, 1)  # (m, 1)
        
        nb_features = X.shape[1]
        
        assert self.W.shape[0] == nb_features, (f"number of features in the model ({self.W.shape[0]}) does not match the number of features in the data ({nb_features})")
        
        # pretty print the def of the data set (X,Y)
        print(f"Data set: X shape = {X.shape}, Y shape = {Y.shape}")

        return X, Y
        
        
        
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
        
    def fit(self, data_frame, target, method="normal", learning_rate=0.01, epochs=1000):
        scaler = Scaler().fit(data_frame)
        scalled_data_frame = scaler.transform(data_frame)
        
        
        self.features = [col for col in data_frame.columns if col != target]
        self.target_column = target
        self.scaler = scaler
        
        
        
        X, Y = self._build_XY(scalled_data_frame)
        
        
        print("------------------------------ before training ------------------------------")
        print(f"real RMSE before training: {np.sqrt(self.compute_mse(data_frame , target) )}")
        
        if method == "normal":
            self.solve_normal_equation(X, Y)
        elif method == "gradient":
            self.batch_gradient_descent(X, Y, learning_rate, epochs)

        print("------------------------------ after training ------------------------------")
        print(f"real RMSE after training: {np.sqrt(self.compute_mse(data_frame , target) )}")
        
        return self



        
