import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    df = pd.read_csv("train.csv")
    print("Данные успешно загружены.")
except FileNotFoundError:
    print("Ошибка: файл 'train.csv' не найден. Убедитесь, что он находится в той же директории, что и скрипт.")
    exit()


print("\nПервые 5 строк датасета:")
print(df.head())

print("\nОбщая информация о датасете:")
df.info()

print("\nОписание числовых столбцов:")
print(df.describe())


print("\nКоличество пропущенных значений в каждом столбце:")
initial_na_counts = df.isnull().sum()
print(initial_na_counts[initial_na_counts > 0]) # Выводим только столбцы с пропусками


print("\n--- Заполнение пропущенных значений ---")


if 'Age' in df.columns and df['Age'].isnull().any():
    age_median = df['Age'].median()
    df['Age'] = df['Age'].fillna(age_median)
    print(f"Пропущенные значения в 'Age' заполнены медианой ({age_median}).")


for col in ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']:
    if col in df.columns and df[col].isnull().any():
        df[col] = df[col].fillna(0)
        print(f"Пропущенные значения в '{col}' заполнены нулями.")


for col in ['CryoSleep', 'VIP']:
    if col in df.columns and df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"Пропущенные значения в '{col}' заполнены модой ({mode_val}).")


for col in ['HomePlanet', 'Destination']:
    if col in df.columns and df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        print(f"Пропущенные значения в '{col}' заполнены модой ({mode_val}).")


if 'Cabin' in df.columns:
    # Разделение 'Cabin' на 'Deck', 'Num', 'Side'
    df[['Deck', 'CabinNum', 'Side']] = df['Cabin'].str.split('/', expand=True)
    # Заполняем пропуски в новых столбцах (например, 'Unknown')
    df['Deck'] = df['Deck'].fillna('Unknown')
    df['CabinNum'] = df['CabinNum'].fillna('-1').astype(int) # Num можно сделать числом
    df['Side'] = df['Side'].fillna('Unknown')
    print("Столбец 'Cabin' разделен на 'Deck', 'CabinNum', 'Side'.")
    # Теперь можно удалить исходный столбец 'Cabin'
    df = df.drop('Cabin', axis=1)
else:
    print("Столбец 'Cabin' отсутствует.")


if 'Name' in df.columns and df['Name'].isnull().any():
    df['Name'] = df['Name'].fillna('Unknown')
    print("Пропущенные значения в 'Name' заполнены 'Unknown'.")


cols_to_drop = ['PassengerId', 'Name']
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
print(f"Столбцы {cols_to_drop} удалены.")


print("\nКоличество пропущенных значений после заполнения:")
final_na_counts = df.isnull().sum()
print(final_na_counts[final_na_counts > 0]) # Выводим только оставшиеся, если есть



print("\n--- Нормализация данных ---")
numeric_cols_for_scaling = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'CabinNum'] # Добавили CabinNum

numeric_cols_for_scaling = [col for col in numeric_cols_for_scaling if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]

if numeric_cols_for_scaling:
    scaler = MinMaxScaler()
    df[numeric_cols_for_scaling] = scaler.fit_transform(df[numeric_cols_for_scaling])
    print(f"Столбцы {numeric_cols_for_scaling} нормализованы с использованием MinMaxScaler.")
    print("\nПервые 5 строк датасета после нормализации:")
    print(df[numeric_cols_for_scaling].head())
else:
    print("Нет подходящих числовых столбцов для нормализации.")


print("\n--- Преобразование категориальных данных (One-hot encoding) ---")

categorical_cols = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Sex', 'Deck', 'Side']

categorical_cols = [col for col in categorical_cols if col in df.columns]

if categorical_cols:
    df = pd.get_dummies(df, columns=categorical_cols, dummy_na=False, drop_first=True)
    print(f"Категориальные столбцы {categorical_cols} преобразованы с использованием One-hot encoding.")
    print("\nПервые 5 строк датасета после One-hot encoding:")
    print(df.head())
    print("\nПример новых столбцов после One-hot encoding:")
    print([col for col in df.columns if any(cat_col in col for cat_col in categorical_cols)][:10])
else:
    print("Нет подходящих категориальных столбцов для преобразования.")


output_filename = "processed_train.csv"
df.to_csv(output_filename, index=False)
print(f"\nОбработанные данные сохранены в файл: {output_filename}")

print("\n--- Процесс обработки завершен ---")