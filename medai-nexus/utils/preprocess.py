import pandas as pd
import numpy as np


def clean_data(df):
    """
    Cleans diabetes dataset by replacing invalid zero values
    with median values.
    """

    columns_to_replace = [
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI'
    ]

    for column in columns_to_replace:
        median_value = df[column].median()
        df[column] = df[column].replace(0, median_value)

    return df