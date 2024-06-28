# Install required libraries if not already installed
# !pip install sentence-transformers scikit-learn matplotlib

from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np
import os
from collections import defaultdict

# Initialize the model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Directory path containing the files
directory_path = 'data/train/'

# Get a list of all files in the directory
files = [os.path.join(directory_path, file) for file in os.listdir(directory_path) if file.endswith('.txt')]

# Dictionary to hold clusters of file contents
clusters = defaultdict(list)

# Function to read the contents of a file
def read_file_contents(filename):
    with open(filename, 'r') as file:
        return file.read()

# List to hold file contents for embedding
file_contents = []
file_names = []
file_topics = []

# Populate the file contents, file names, and topics
for file in files:
    topic = os.path.basename(file).split("__")[0]
    content = read_file_contents(file)
    file_contents.append(content)
    file_names.append(file)
    file_topics.append(topic)

# Generate embeddings for the file contents
embeddings = model.encode(file_contents, convert_to_tensor=True)

# Group the files by topic
grouped_files = defaultdict(list)
for topic, file, embedding in zip(file_topics, file_names, embeddings):
    grouped_files[topic].append((file, embedding))

# Extract embeddings and corresponding topics for plotting
all_embeddings = [embedding.cpu().numpy() for _, embedding in [item for sublist in grouped_files.values() for item in sublist]]
all_topics = [topic for topic in grouped_files for _ in grouped_files[topic]]

# Convert to numpy array
embeddings_np = np.array(all_embeddings)

# Reduce dimensions to 2D using PCA
pca = PCA(n_components=2)
reduced_embeddings = pca.fit_transform(embeddings_np)

# Plotting the reduced embeddings
plt.figure(figsize=(12, 8))

# Create a color map for different topics
unique_topics = list(set(all_topics))
color_map = {topic: idx for idx, topic in enumerate(unique_topics)}

for topic in unique_topics:
    indices = [i for i, t in enumerate(all_topics) if t == topic]
    plt.scatter(reduced_embeddings[indices, 0], reduced_embeddings[indices, 1], label=topic)

plt.legend()
plt.title('Embedding Space of File Contents by Topic')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.show()