
import pandas as pd
from sklearn.model_selection import train_test_split

# Let's create a function to prepare the data for modeling. This will include
# handling missing values, encoding categorical variables, and scaling numerical features,
# and splitting the data into training and testing sets.
def prepare_data(df):
    # Handle Fe male in gender column. We are assuming that 'Fe male' is a typo and should be 'Female', but not a typo for 'Male'.
    count_fe_male = df[df['Gender'] == 'Fe Male'].shape[0]
    print(f"Found {count_fe_male} instances of 'Fe Male' in the Gender column. Replacing with 'Female'.")
    df['Gender'] = df['Gender'].replace('Fe Male', 'Female')
    print(f"{'Gender'}: {df['Gender'].unique()}", end="\n\n")

    # Let's merge Unmarried and Single into one category called 'Unmarried' in the MaritalStatus column.
    count_unmarried = df[df['MaritalStatus'] == 'Unmarried'].shape[0]
    count_single = df[df['MaritalStatus'] == 'Single'].shape[0]
    print(f"Found {count_unmarried} instances of 'Unmarried' in the MaritalStatus column.")
    print(f"Found {count_single} instances of 'Single' in the MaritalStatus column.")
    df['MaritalStatus'] = df['MaritalStatus'].replace(['Unmarried', 'Single'], 'Unmarried')
    print(f"{'MaritalStatus'}: {df['MaritalStatus'].unique()}", end="\n\n")

    # Separate features and target variable
    X = df.drop(columns=['Unnamed: 0', 'CustomerID', 'ProdTaken'])  # Drop CustomerID as it's not a feature
    y = df['ProdTaken']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # We need to save the training and testing sets for later use in model training and evaluation. Let's save them as CSV files.
    X_train.to_csv("tourism_project/data/X_train.csv", index=False)
    X_test.to_csv("tourism_project/data/X_test.csv", index=False)
    y_train.to_csv("tourism_project/data/y_train.csv", index=False)
    y_test.to_csv("tourism_project/data/y_test.csv", index=False)

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    df = pd.read_csv("tourism_project/data/tourism.csv")
    prepare_data(df)
