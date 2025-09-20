import os
import pandas as pd
import numpy as np
from bertopic import BERTopic
from config import reddit_data_dir, topics_output_dir 

# Define directories that contain the reference set documents
corpus = os.path.join(reddit_data_dir, "reference_set")
os.makedirs(corpus, exist_ok=True)

# Read all .txt files and save their contents in a list
documents = []
filenames = []
for filename in sorted(os.listdir(corpus)):
    filepath = os.path.join(corpus, filename)
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as file:
        text = file.read()
        documents.append(text)
        filenames.append(filename)

# Instantiate and fit the BERTopic model
topic_model = BERTopic(calculate_probabilities=True)
topics, probs = topic_model.fit_transform(documents)

### Creating .xlxs outputs ###

# Save topic info as a DataFrame #
topic_clusters_overview = topic_model.get_topic_info()
topic_clusters_overview = topic_clusters_overview.iloc[:, :-1]  # Remove the last column (first from the right)
output_path = os.path.join(topics_output_dir, "document_topic_overview.xlsx")
topic_clusters_overview.to_excel(output_path, index=False) 

# Saving each document's assigned topic and its probability

# Convert the list of probability vectors into a NumPy array
probs_array = np.array(probs)

# Get the probability of the assigned topic for each document
assigned_topic_probs = [probs_array[i][topic] for i, topic in enumerate(topics)]

# Create the DataFrame
topic_clusters_detailed = pd.DataFrame({
    "Filename": filenames,
    "Assigned Topic": topics,
    "Assigned Topic Probability": assigned_topic_probs 
})

# Sort: first by Assigned Topic (ascending), then by Probability (descending)
topic_clusters_detailed = topic_clusters_detailed.sort_values(
    by=["Assigned Topic", "Assigned Topic Probability"],
    ascending=[True, False]
)

# Save to Excel
output_path = os.path.join(topics_output_dir, "document_topic_detailed.xlsx")
topic_clusters_detailed.to_excel(output_path, index=False)
