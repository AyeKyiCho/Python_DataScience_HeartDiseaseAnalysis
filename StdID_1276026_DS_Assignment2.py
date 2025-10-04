#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Question 1
# Step 2: Import necessary libraries
import matplotlib.pyplot as plt
import pandas as pd
# Step 3: Load the dataset
dataset = pd.read_csv("heart.csv")  
# Step 4: Separate labels from data
data = dataset.iloc[:, :-1] 
labels = dataset.iloc[:, -1]
# Step 5: Create the figure and axes with a 4x4 grid
fig, ax = plt.subplots(ncols=4, nrows=4, figsize=(20, 10))
# Step 6: Plot histograms for the 13 features
data.hist(ax=ax.flatten()[:13])
# Step 7: Adjust layout and show the plot
fig.tight_layout()
plt.show()


# In[2]:


# Question 3
# Step 1: Import necessary libraries
import matplotlib.pyplot as plt
import pandas as pd
# Load the dataset
dataset = pd.read_csv("heart.csv") 
# Separate labels from data
data = dataset.iloc[:, :-1]  # Assuming last column is labels
labels = dataset.iloc[:, -1]
# Create the figure and axes with a 4x4 grid
fig, ax = plt.subplots(ncols=4, nrows=4, figsize=(20, 10))
# Step 2: Iterate through the features and plot histograms
for i in range(13):
    # Step 3: Plot histogram for each feature
    ax.flatten()[i].hist(data.iloc[:, i])    
    # Step 4: Set title for each histogram
    ax.flatten()[i].set_title(data.columns[i], fontsize=15)
# Step 5: Adjust layout and show the plot
fig.tight_layout()
plt.show()


# In[3]:


# Question 4 Continuous Histogram Plots
# Step 1: Import necessary libraries
import matplotlib.pyplot as plt
import pandas as pd
# Load the dataset
dataset = pd.read_csv("heart.csv") 
# Separate labels from data
data = dataset.iloc[:, :-1]  # Assuming last column is labels
labels = dataset.iloc[:, -1]
# Create the figure and axes with a 4x4 grid
fig, ax = plt.subplots(ncols=4, nrows=4, figsize=(20, 10))
# Step 2: Create continuous histogram plots (density plots)
data.plot(ax=ax.flatten()[:13], kind='density', subplots=True, sharex=False)
# Step 3: Adjust layout and show the plot
fig.tight_layout()
plt.show()


# In[4]:


# Question 5 Box Plots
# Step 1: Import necessary libraries
import matplotlib.pyplot as plt
import pandas as pd
# Load the dataset
dataset = pd.read_csv("heart.csv") 
# Separate labels from data
data = dataset.iloc[:, :-1]  # Assuming last column is labels
labels = dataset.iloc[:, -1]
# Create the figure and axes with a 4x4 grid
fig, ax = plt.subplots(ncols=4, nrows=4, figsize=(20, 10))
# Step 2: Create box plots
data.plot(ax=ax.flatten()[:13], kind='box', subplots=True, sharex=False, sharey=False)
# Step 3: Adjust layout and show the plot
fig.tight_layout()
plt.show()


# In[5]:


# Question 6
# Step 1: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
# Load the dataset
dataset = pd.read_csv("heart.csv")  
# Separate features (data) from labels
data = dataset.iloc[:, :-1]  # Assuming the last column is the target
labels = dataset.iloc[:, -1]  # Extract the labels (heart disease presence)
# Create 13x13 figure with subplots
fig, ax = plt.subplots(ncols=13, nrows=13, figsize=(30, 30))
# Step 2: Generate the scatter matrix plot
scatter_matrix(data, ax=ax, figsize=(30, 30), diagonal="hist")
# Step 3: Adjust layout and display the plot
fig.tight_layout()
plt.show()


# In[6]:


# Question 8
# Step 1: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
# Load the dataset
file_path = "winequalityN.csv"
df = pd.read_csv(file_path)
# Step 2: Drop the first column (red/white classification)
df = df.iloc[:, 1:]
# Step 3: Convert 'quality' column into binary classification
df['quality'] = df['quality'].apply(lambda x: 1 if x >= 8 else 0)
# Separate features and target
X = df.drop(columns=['quality'])
y = df['quality']
# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Step 4: Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
# Apply t-SNE
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)
# Plot PCA results
plt.figure(figsize=(7, 7))
plt.scatter(X_pca[y==0, 0], X_pca[y==0, 1], c='pink', alpha=0.5, label='low-quality')
plt.scatter(X_pca[y==1, 0], X_pca[y==1, 1], c='red', alpha=1, label='quality')
plt.xlabel("Principal Component - 1")
plt.ylabel("Principal Component - 2")
plt.title("PCA of Wine Quality Dataset")
plt.legend()
plt.show()
# Plot t-SNE results
plt.figure(figsize=(7, 7))
plt.scatter(X_tsne[y==0, 0], X_tsne[y==0, 1], c='pink', alpha=0.5, label='low-quality')
plt.scatter(X_tsne[y==1, 0], X_tsne[y==1, 1], c='red', alpha=1, label='quality')
plt.xlabel("t-SNE Component - 1")
plt.ylabel("t-SNE Component - 2")
plt.title("t-SNE of Wine Quality Dataset")
plt.legend()
plt.show()


# In[7]:


# Question 9
# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
# Step 1: Load dataset
dataset = pd.read_csv("winequalityN.csv")  
# Step 2: Drop first column (assuming it contains 'red' or 'white' labels)
data = dataset.iloc[:, 1:]  # Drop the first column
# Step 3: Convert quality scores to binary (0 for low-quality, 1 for high-quality)
data["quality"] = data["quality"].apply(lambda x: 1 if x >= 8 else 0)
# Step 4: Standardize the data (PCA performs better when features are scaled)
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data.iloc[:, :-1])  # Exclude 'quality' column
# Step 5: Apply PCA with 11 components
pca = PCA(n_components=11)
principal_components = pca.fit_transform(scaled_data)
# Step 6: Extract Principal Component 8 (index 7) and Principal Component 9 (index 8)
pc8 = principal_components[:, 7]
pc9 = principal_components[:, 8]
# Step 7: Plot the results
plt.figure(figsize=(8, 6))
plt.scatter(pc8[data["quality"] == 0], pc9[data["quality"] == 0], color="pink", label="low-quality", alpha=0.5)
plt.scatter(pc8[data["quality"] == 1], pc9[data["quality"] == 1], color="red", label="high-quality", alpha=0.7)
# Step 8: Add labels and legend
plt.xlabel("Principal Component 8")
plt.ylabel("Principal Component 9")
plt.title("PCA of Wine Quality Dataset")
plt.legend()
# Step 9: Show plot
plt.show()


# In[ ]:




