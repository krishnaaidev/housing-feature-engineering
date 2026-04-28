from src.feature_engineering import HousingFeatureEngineer

def main():
    engineer = HousingFeatureEngineer()
    raw = engineer.load_data()
    engineered = engineer.fit_transform(raw)
    engineer.save_engineered(engineered)

if __name__ == "__main__":
    main()