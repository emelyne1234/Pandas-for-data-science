#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt


# In[2]:


iris_df = sns.load_dataset('iris');


# In[3]:


# display  the first 5 rows of the DataFrame.

iris_df.head()


# In[4]:


# Check the basic information about the DataFrame, including data types and missing values.
iris_df.info()


# In[5]:


# Display summary statistics for numerical columns.
iris_df.describe()


# In[6]:


#  Check for duplicate rows in the DataFrame and remove them if any.
iris_df.drop_duplicates()


# In[7]:


iris_df.shape


# In[8]:


# Rename the columns of the DataFrame to ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species'].

iris_df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']


# In[9]:


# Create a new column called 'sepal_area' which is the product of sepal_length and sepal_width.
iris_df['sepal_area'] = iris_df['sepal_width'] * iris_df['sepal_length']


# In[10]:


iris_df.head()


# In[11]:


# Create a new DataFrame called iris_subset containing only rows where 'petal_length' is greater than 3.5.
iris_subset = iris_df[iris_df['petal_length'] > 3.5]


# In[12]:


iris_subset.head(18)


# In[13]:


# Reset the index of iris_subset.
iris_subset.reset_index(inplace = True)


# In[14]:


iris_subset.head()


# In[15]:


#  Calculate the mean 'petal_width' for each species.
iris_df.groupby('species')['petal_width'].mean()


# In[16]:


# Find the maximum 'sepal_length' and the corresponding 'species'.
iris_df.groupby('species')['sepal_length'].max()


# In[17]:


# Count the number of occurrences of each 'species' in the DataFrame
iris_df.groupby('species').count()


# In[18]:


iris_df.shape


# In[19]:


iris_df.plot(kind = 'line', title='iris dataframe')


# In[20]:


# Plot a histogram showing the distribution of 'petal_length' for each species.
iris_df['petal_length'].plot.hist()


# In[21]:


# Create a scatter plot showing 'sepal_length' vs 'sepal_width'. Color the points based on the 'species'.
sns.scatterplot(data=iris_df, x='sepal_length', y='sepal_width', hue='species')


# In[22]:


# Plot a boxplot for each numerical column in the DataFrame.
iris_df.boxplot()


# In[23]:


iris_df.plot.area(figsize=(10,7))


# In[24]:


# Create a pairplot for the DataFrame, with points colored by 'species'.
sns.pairplot(data=iris_df, hue='species')


# In[25]:


# Export the modified DataFrame (iris_df with renamed columns) to a CSV file named 'iris_modified.csv'.
iris_df.to_csv('iris_modified.csv', index=False)

