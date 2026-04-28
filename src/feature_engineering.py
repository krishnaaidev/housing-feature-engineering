import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from src.config import RAW_DATA_URL, RAW_DATA_PATH, ENGINEERED_DATA_PATH, TARGET_COL

class HousingFeatureEngineer:
    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.encoder = OneHotEncoder(drop="first", sparse_output=False)
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        self.numeric_cols = None

    def load_data(self, from_url=RAW_DATA_URL, local_path=RAW_DATA_PATH):
        if local_path.exists():
            df = pd.read_csv(local_path)
        else:
            df = pd.read_csv(from_url)
            df.to_csv(local_path, index=False)
        return df

    def fit_transform(self, df):
        target = df[TARGET_COL].copy()
        df = df.drop(columns=[TARGET_COL])

        df["total_bedrooms"] = self.imputer.fit_transform(df[["total_bedrooms"]])
        df["rooms_per_household"] = df["total_rooms"] / df["households"]
        df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
        df["population_per_household"] = df["population"] / df["households"]

        self.numeric_cols = [
            "longitude", "latitude", "housing_median_age",
            "total_rooms", "total_bedrooms", "population",
            "households", "median_income",
            "rooms_per_household", "bedrooms_per_room", "population_per_household"
        ]
        X_num = df[self.numeric_cols]
        X_int = self.poly.fit_transform(X_num)
        inter_names = self.poly.get_feature_names_out(self.numeric_cols)
        df = df.drop(columns=self.numeric_cols).join(
            pd.DataFrame(X_int, columns=inter_names, index=df.index)
        )

        ohe = self.encoder.fit_transform(df[["ocean_proximity"]])
        ohe_names = self.encoder.get_feature_names_out(["ocean_proximity"])
        df_ohe = pd.DataFrame(ohe, columns=ohe_names, index=df.index)
        df = df.drop(columns=["ocean_proximity"]).join(df_ohe)

        feature_cols = df.columns.tolist()
        scaled = self.scaler.fit_transform(df[feature_cols])
        df_scaled = pd.DataFrame(scaled, columns=feature_cols, index=df.index)
        df_scaled[TARGET_COL] = target.values
        return df_scaled

    def save_engineered(self, df, path=ENGINEERED_DATA_PATH):
        df.to_csv(path, index=False)
        print(f"✅ Engineered dataset saved to {path} (shape {df.shape})")