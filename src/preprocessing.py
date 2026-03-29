import pandas as pd
import numpy as np

class CarPreprocessing:
    def __init__(self):
        pass

    def clean_data(self, df):
        df = df.copy()

        # توحيد أسماء الأعمدة
        df.columns = df.columns.str.replace(" ", "_")

        # حذف الأعمدة غير المهمة
        df.drop(['ID', 'Random_notes'], axis=1, inplace=True, errors='ignore')

        # تنظيف السعر
        df['Price'] = df['Price'].astype(str).str.replace('$','').str.replace(',','')
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce')

        df['Engine_volume'] = df['Engine_volume'].astype(str).str.extract(r'(\d+\.?\d*)')
        df['Engine_volume'] = pd.to_numeric(df['Engine_volume'], errors='coerce')

        df['Mileage'] = df['Mileage'].astype(str).str.replace('KM','')
        df['Mileage'] = pd.to_numeric(df['Mileage'], errors='coerce')

        df['Doors'] = df['Doors'].astype(str).str.extract(r'(\d+)')
        df['Doors'] = pd.to_numeric(df['Doors'], errors='coerce')

        return df

    def handle_missing(self, df):
        df = df.copy()

        df['Levy'] = pd.to_numeric(df['Levy'], errors='coerce')

        df['Levy'] = df['Levy'].fillna(df['Levy'].median())
        df['Mileage'] = df['Mileage'].fillna(df['Mileage'].median())

        if 'Color' in df.columns:
            df['Color'] = df['Color'].fillna(df['Color'].mode()[0])

        df = df.dropna()

        return df

    def feature_engineering(self, df):
        from datetime import datetime
        df = df.copy()

        current_year = datetime.now().year

        if 'Prod._year' in df.columns:
            df['Age_of_car'] = current_year - df['Prod._year']
        elif 'Prod_year' in df.columns:
            df['Age_of_car'] = current_year - df['Prod_year']

        return df

    def fit_transform(self, df):
        df = self.clean_data(df)
        df = self.handle_missing(df)
        df = self.feature_engineering(df)

        return df