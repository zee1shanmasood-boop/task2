import os 
import pandas as pd
from sklearn.cluster import KMeans
print(os.listdir('archive (2)'))
df = pd.read_csv('archive (2)/Mall_Customers.csv')
print(df.head())
print(df.isnull().sum())
x=df[['Annual Income (k$)','Spending Score (1-100)']]
kmeans=KMeans(n_clusters=5,random_state=42,n_init=10)
kmeans.fit(x)
df['Cluster']=kmeans.labels_
#scater plot
import matplotlib.pyplot as plt
plt.scatter(df['Annual Income (k$)'],df['Spending Score (1-100)'],c=df['Cluster'])
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Clusters')
plt.show()