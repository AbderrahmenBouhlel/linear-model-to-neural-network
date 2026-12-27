import pandas as pd



class Scaler:
        
        
    def __init__(self):
        self._means = None # pands Serie , one mean per column
        self._stds = None   # pandas Serie , one std per column

    @property
    def means(self):
        if self._means is None:
            raise ValueError("Scaler has not been fitted yet. Call fit() first.")
        return self._means

    @property
    def stds(self):
        if self._stds is None:
            raise ValueError("Scaler has not been fitted yet. Call fit() first.")
        return self._stds
    
    
    def fit(self, df: pd.DataFrame):
        """
        Compute the mean and standard deviation for each column in the DataFrame.
        """
        self._means = df.mean()
        self._stds = df.std()
        
        return self
      
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a NEW scaled DataFrame, using the stored mean and std.
        The original df must not be changed.
        """
        
        if self._means is None or self._stds is None:
            raise ValueError("Scaler has not been fitted yet. Call fit() first.")
        
        
        # allow the input df to not contain all the columns 
        means = self._means[df.columns]
        stds = self._stds[df.columns]
        
        scaled_df = (df - means) / stds
        return scaled_df
    
    
    
    
    # values : numpy array or pandas Series of scaled values
    def inverse_transform(self, values, column: str):
        """
        Convert scaled values of one column back to real values.
        Example: inverse_transform(prediction, "price") -> price in dollars.
        """
        if self.means is None or self.stds is None:
            raise ValueError("Scaler has not been fitted yet. Call fit() first.")
        
        if column not in self.means.index:
            raise ValueError(f"Column '{column}' not found in the fitted DataFrame.")
        
        mean = self.means[column]
        std = self.stds[column]
        return values * std + mean