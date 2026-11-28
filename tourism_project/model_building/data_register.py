
import pandas as pd


def load_data(file_path):
    return pd.read_csv(file_path)

def check_columns(df, expected_columns):
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    return True

def main():
    file_path = "tourism_project/data/tourism.csv"
    expected_columns = ['CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier',
                        'Occupation', 'Gender', 'NumberOfPersonVisiting', 'PreferredPropertyStar',
                        'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 'NumberOfChildrenVisiting',
                        'Designation', 'MonthlyIncome', 'PitchSatisfactionScore', 'NumberOfFollowups',
                        'ProductPitched', 'DurationOfPitch']
    
    df = load_data(file_path)
    print("Shape of the loaded data:", df.shape, end="\n\n")
    print("Columns in the loaded data:", df.columns.tolist(), end="\n\n")
    print("Missing values in the loaded data:\n", df.isnull().sum(), end="\n\n")
    print("Target class distribution:\n", df['ProdTaken'].value_counts(), end="\n\n")
    print("Data types of the loaded data:\n", df.dtypes, end="\n\n")
    print("Unique values in each column:\n", df.nunique(), end="\n\n")
    
    check_columns(df, expected_columns)

    # Find the categorical columns in the dataset
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
    print("Categorical columns:", categorical_columns, end="\n\n")
    for col in categorical_columns:
        print(f"{col}: {df[col].unique()}")

    # Also, check if following columns has any negative or zero values
    non_zero_columns = ['Age', 'NumberOfPersonVisiting', 'PreferredPropertyStar', 'MonthlyIncome']
    for col in non_zero_columns:
        if col in df.columns:
            print(f"{col} column has {df[df[col] <= 0].shape[0]} negative or zero values.", end="\n\n")

    print(f"{df['ProdTaken'].name}: {df['ProdTaken'].unique()}", end="\n\n")

    print("Data loaded and columns verified successfully.")

if __name__ == "__main__":
    main()
