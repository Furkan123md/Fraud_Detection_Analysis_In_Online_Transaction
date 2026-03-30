import pandas as pd

df = pd.read_csv('Bank_Transaction_Fraud_Detection.csv')
print('shape', df.shape)
print('columns', df.columns.tolist())
print(df.head(5).to_string(index=False))
