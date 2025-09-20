import os
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegressionCV
from nltk.tokenize import WhitespaceTokenizer
from nltk.stem import PorterStemmer
from math import lgamma
from tqdm import tqdm

from config import reddit_data_dir, log_dir, search_terms 

# === CONFIGURATION ===
include_pattern = "|".join(search_terms)

# === Load reference documents ===
def load_documents_from_dir(directory):
    docs = []
    filenames = []
    for fname in os.listdir(directory):
        if fname.endswith(".txt"):
            with open(os.path.join(directory, fname), 'r', encoding='utf-8') as f:
                docs.append(f.read().lower())
                filenames.append(fname)
    return docs, filenames

# Ensure the reference set directory exists
ref_path = os.path.join(reddit_data_dir, "reference_set")
os.makedirs(ref_path, exist_ok=True)

# Applying the function to load reference documents
ref_docs_raw, ref_filenames = load_documents_from_dir(ref_path)

# === Mask used keywords in reference set ===
def mask_keywords(texts, pattern):
    return [re.sub(pattern, '', text, flags=re.IGNORECASE) for text in texts]

ref_docs = mask_keywords(ref_docs_raw, include_pattern)

# Print how many reference documents were loaded
ref_post_count = sum(1 for fname in ref_filenames if "comment" not in fname.lower()) #posts 
ref_comment_count = sum(1 for fname in ref_filenames if "comment" in fname.lower()) #comments

print(f"Loaded {ref_post_count} posts and {ref_comment_count} comments "
      f"from the reference set (total: {len(ref_docs)} documents).")

# === Load and filter search set ===

# Define search set path
search_path = os.path.join(reddit_data_dir, "search_set")
os.makedirs(search_path, exist_ok=True)

# Parse reference set log to determine sample sizes
log_file = os.path.join(log_dir, "reference_set_log.txt")
with open(log_file, "r", encoding='utf-8') as f:
    log_content = f.read()

ref_posts_match = re.search(r"Total reference posts saved:\s*(\d+)", log_content)
ref_comments_match = re.search(r"Total reference comments saved:\s*(\d+)", log_content)

if not ref_posts_match or not ref_comments_match:
    raise ValueError("Could not parse post/comment counts from reference_set_log.txt")

ref_post_count = int(ref_posts_match.group(1))
ref_comment_count = int(ref_comments_match.group(1))

sample_post_count = ref_post_count * 2
sample_comment_count = ref_comment_count * 2

# List all documents in the search set
search_files = [f for f in os.listdir(search_path) if f.endswith(".txt")]
post_files = [f for f in search_files if "comment" not in f.lower()]
comment_files = [f for f in search_files if "comment" in f.lower()]

# Load and filter all documents before sampling
def load_and_filter(files, pattern):
    texts = []
    filenames = []
    for fname in files:
        with open(os.path.join(search_path, fname), 'r', encoding='utf-8') as f:
            text = f.read().lower()
            if not re.search(pattern, text, flags=re.IGNORECASE):
                texts.append(text)
                filenames.append(fname)
    return texts, filenames

# Exclude documents containing the keywords before sampling
include_pattern = "|".join(re.escape(term) for term in search_terms)  # if not already defined
filtered_post_texts, filtered_post_files = load_and_filter(post_files, include_pattern)
filtered_comment_texts, filtered_comment_files = load_and_filter(comment_files, include_pattern)

# Make sure we have enough after filtering
if sample_post_count > len(filtered_post_files) or sample_comment_count > len(filtered_comment_files):
    raise ValueError("Not enough filtered documents to sample the required amount")

# Sample the required amount
np.random.seed(42) # For reproducibility
sampled_post_indices = np.random.choice(len(filtered_post_files), sample_post_count, replace=False)
sampled_comment_indices = np.random.choice(len(filtered_comment_files), sample_comment_count, replace=False)

search_docs = [filtered_post_texts[i] for i in sampled_post_indices] + \
              [filtered_comment_texts[i] for i in sampled_comment_indices]
search_filenames = [filtered_post_files[i] for i in sampled_post_indices] + \
                   [filtered_comment_files[i] for i in sampled_comment_indices]

print(f"Loaded {sample_post_count} posts and {sample_comment_count} comments "
      f"from the filtered search set (total: {len(search_docs)} documents).")

# === Tokenize, clean, and stem ===
tokenizer = WhitespaceTokenizer()
stemmer = PorterStemmer()

def preprocess(texts):
    processed = []
    for text in tqdm(texts):
        tokens = tokenizer.tokenize(text)
        tokens = [re.sub(r'\d+', '', token) for token in tokens if token.strip() != '']
        stemmed = [stemmer.stem(token) for token in tokens if token]
        processed.append(" ".join(stemmed))
    return processed

# === SPLIT TRAIN/TEST SETS ===
# Split reference and search sets into 50% train / 50% test for classifier and stats

np.random.seed(42)  # for reproducibility

# Indices for reference docs and search docs separately
ref_indices = np.arange(len(ref_docs))
search_indices = np.arange(len(search_docs))

# Shuffle and split indices for reference docs
np.random.shuffle(ref_indices)
ref_train_idx = ref_indices[:len(ref_docs)//2]
ref_test_idx = ref_indices[len(ref_docs)//2:]

# Shuffle and split indices for search docs
np.random.shuffle(search_indices)
search_train_idx = search_indices[:len(search_docs)//2]
search_test_idx = search_indices[len(search_docs)//2:]

# Create training documents and labels (50% ref + 50% search)
train_docs = [ref_docs[i] for i in ref_train_idx] + [search_docs[i] for i in search_train_idx]
train_labels = [1] * len(ref_train_idx) + [0] * len(search_train_idx)

# Create test documents and labels (only search test docs, for stats)
test_docs = [search_docs[i] for i in search_test_idx]
test_labels = [0] * len(search_test_idx)  # test set is only search docs, labeled 0 (unknown true labels)

# Preprocess train and test docs separately
train_docs_processed = preprocess(train_docs)
test_docs_processed = preprocess(test_docs)

# === Vectorize and create DTM ===
vectorizer = CountVectorizer(max_df=0.95, stop_words='english', ngram_range=(1,2))
DTM_train = vectorizer.fit_transform(train_docs_processed)
DTM_test = vectorizer.transform(test_docs_processed)

# === Packaging the training data ===
DTM_train_data = {
    "DTM": DTM_train,
    "labels": train_labels
}

# === Fit Lasso Logistic Regression on training data ===
clf = LogisticRegressionCV(penalty='l1', solver='liblinear', max_iter=20000, cv=5, n_jobs=-1)
clf.fit(DTM_train_data['DTM'], DTM_train_data['labels'])

# === Predict on test documents only ===
probs_test = clf.predict_proba(DTM_test)[:, 1]  # probability of positive class
preds_test = (probs_test >= 0.25).astype(int) # threshold at 0.25

# === Create new label array for test docs only: Target / Not target ===
set_var_test = []
for p in preds_test:
    if p == 1:
        set_var_test.append('Target')
    else:
        set_var_test.append('Not target')

# === Log filenames predicted as Target from test search set ===
target_filenames = []
for i, label in enumerate(set_var_test):
    if label == 'Target':
        target_filenames.append(search_filenames[search_test_idx[i]])

target_log_path = os.path.join(log_dir, "search_docs_pred_as_target.txt")
with open(target_log_path, 'w', encoding='utf-8') as log_file:
    log_file.write("Target filenames:\n")
    for filename in target_filenames:
        log_file.write(filename + "\n")

print(f"Logged {len(target_filenames)} target filenames to {target_log_path}")

# === Split test set documents into Target and Not target ids ===
target_ids = [i for i, s in enumerate(set_var_test) if s == 'Target']
not_target_ids = [i for i, s in enumerate(set_var_test) if s == 'Not target']

# === Token stats with debug and safety for empty groups ===
def get_stats(ids, group_name="", DTM_matrix=None):
    print(f"Calculating stats for {group_name}: Number of documents = {len(ids)}")
    if len(ids) == 0:
        print(f"Warning: No documents in group '{group_name}' - returning zeros to avoid division by zero.")
        zero_shape = (1, DTM_matrix.shape[1])
        freq = np.zeros(zero_shape)
        doc_count = np.zeros(zero_shape)
        prop = np.zeros(zero_shape)
    else:
        freq = np.sum(DTM_matrix[ids, :], axis=0)
        doc_count = np.sum(DTM_matrix[ids, :] > 0, axis=0)
        prop = doc_count / len(ids)
    return freq, doc_count, prop

t_freq, t_docs, t_prop = get_stats(target_ids, "Target", DTM_test)
nt_freq, nt_docs, nt_prop = get_stats(not_target_ids, "Not target", DTM_test)

# === Filter tokens ===
keep = np.array(t_prop >= nt_prop).flatten()

# === Log-likelihood ===
def llik(t, nt, T, NT):
    x1 = ((lgamma(t + 1) + lgamma(nt + 1)) - lgamma(t + nt + 2))
    x2 = ((lgamma(T - t + 1) + lgamma(NT - nt + 1)) - lgamma(T - t + NT - nt + 2))
    return x1 + x2

T_total = len(target_ids)
NT_total = len(not_target_ids)
llik_scores = []

for i in range(DTM_test.shape[1]):
    if keep[i]:
        l = llik(t_docs[0, i], nt_docs[0, i], T_total, NT_total)
    else:
        l = -np.inf
    llik_scores.append(l)

# === Top keywords with stats (filtered by t_prop > nt_prop) ===
terms = np.array(vectorizer.get_feature_names_out())

# Get top 30 indices sorted by log-likelihood score
top_indices_all = np.argsort(llik_scores)[-30:][::-1]

# Filter to keep only those where target proportion > not target proportion
filtered_indices = [i for i in top_indices_all if t_prop[0, i] > nt_prop[0, i]]

# Prepare output lines for logging
output_lines = []
output_lines.append("Top distinguishing keywords with stats (T_Prop > NT_Prop):\n")
output_lines.append(f"{'Keyword':<20} {'T_%':>6} {'NT_%':>8} {'T_Prop':>8} {'NT_Prop':>8} {'LLik_Score':>12}\n")

for idx in filtered_indices:
    kw = terms[idx]
    t_doc_count = t_docs[0, idx]
    nt_doc_count = nt_docs[0, idx]

    # Convert to percentage of total docs in each class
    t_doc_pct = (t_doc_count / T_total) * 100 if T_total > 0 else 0
    nt_doc_pct = (nt_doc_count / NT_total) * 100 if NT_total > 0 else 0

    t_prop_val = t_prop[0, idx]
    nt_prop_val = nt_prop[0, idx]
    ll_score = llik_scores[idx]

    line = f"{kw:<20} {t_doc_pct:6.1f}% {nt_doc_pct:8.3f}% {t_prop_val:8.3f} {nt_prop_val:8.3f} {ll_score:12.3f}\n"
    output_lines.append(line)

# Print to console
print("Top distinguishing keywords with stats (T_Prop > NT_Prop):")
print("".join(output_lines))

# Append to log file
keywords_log_path = os.path.join(log_dir, "keywords.txt")
with open(keywords_log_path, 'w', encoding='utf-8') as log_file:
    log_file.writelines(output_lines)
    log_file.write("\nDocument category counts:\n")
    log_file.write(f"Reference documents (train): {len(ref_train_idx)}\n")
    log_file.write(f"Reference documents (test, not used in stats): {len(ref_test_idx)}\n")
    log_file.write(f"Target documents (test predicted): {len(target_ids)}\n")
    log_file.write(f"Not-target documents (test predicted): {len(not_target_ids)}\n")

print(f"Logged filtered top keywords with stats and document counts to {keywords_log_path}")
