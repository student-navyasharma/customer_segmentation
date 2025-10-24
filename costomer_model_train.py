import os
os.chdir(r'c:\Users\hp\Downloads\ml_projects\customer_segmentation')
import pandas as pd
data=pd.read_csv('customer_data.csv')
print(data.head())
print(data.info())
print(data.shape)
print(data.isnull().sum())
print(data.describe())
print(data.columns)
import matplotlib.pyplot as plt
import seaborn as sns
# sns.pairplot(data)
# plt.show()
#convert categorical variables into numerical variables
from sklearn.preprocessing import StandardScaler,LabelEncoder
le=LabelEncoder()
for col in data.select_dtypes(include ='object').columns:
    data[col]=le.fit_transform(data[col])
#scaling the data
scaler=StandardScaler()
data_scaled=scaler.fit_transform(data)
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
wcss=[]      #within clusters sum of squares   ...lower the wcss better the model->tighter
for i in range(1, 11):
    kmeans=KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(data_scaled)
    wcss.append(kmeans.inertia_)
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')   
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()
#From the elbow graph we can see that the optimal number of clusters is 4
kmeans=KMeans(n_clusters=4, init='k-means++', random_state=42)
data['Cluster']=kmeans.fit_predict(data_scaled)
print(data.groupby('Cluster').mean())
sns.scatterplot(x='income', y='spending', hue='Cluster', data=data, palette='tab10')
plt.title('Customer Segments based on Income and Spending')
plt.show()

#pickle files
import pickle
with open('kmeans_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model and scaler have been saved as pickle files.")  
