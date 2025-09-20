import os
from config import reddit_data_dir, log_dir, get_reddit_instance, search_terms, query

reddit = get_reddit_instance()
subreddit = reddit.subreddit('RedPillWomen')

# Define directories to save posts and comments
ref_path = os.path.join(reddit_data_dir, "reference_set")
os.makedirs(ref_path, exist_ok=True)

# ----------------------------
# Reference Set: documents exclusively including search terms
# ----------------------------
post_count = 0
comment_count = 0
for idx, post in enumerate(subreddit.search(query, time_filter="all", limit=None), start=1):
    post_text = post.title + "\n\n" + post.selftext
    post_filename = f'post_{idx}.txt'
    post_filepath = os.path.join(ref_path, post_filename)
    with open(post_filepath, 'w', encoding='utf-8') as f:
        f.write(post_text.strip())
    post_count += 1
    print(f"Saved ref {post_filename}")

    post.comments.replace_more(limit=None)
    for c_idx, comment in enumerate(post.comments.list(), start=1):
        if len(comment.body.strip()) < 10:
            continue  # Skip short or deleted/removed comments

        comment_body = comment.body.lower()
        if "i am a bot" in comment_body:
            continue  # Skip bot-generated comments

        if any(term in comment_body for term in search_terms):   # Uncomment to save ONLY comments with keywords
    
            # Remove quoted lines (starting with '>') and empty lines
            cleaned_comment = "\n".join(
                line for line in comment.body.strip().splitlines()
                if not line.strip().startswith(">") and line.strip() != ""
            )

            comment_filename = f'post_{idx}_comment_{c_idx}.txt'   
            comment_filepath = os.path.join(ref_path, comment_filename) 
            with open(comment_filepath, 'w', encoding='utf-8') as cf:
                cf.write(cleaned_comment)
            comment_count += 1
            print(f"Saved ref {comment_filename}")

ref_log_path = os.path.join(log_dir, "reference_set_log.txt")
with open(ref_log_path, 'w', encoding='utf-8') as log_file:
    log_file.write(f"Total reference posts saved: {post_count}\n")
    log_file.write(f"Total reference comments saved: {comment_count}\n")

print(f"Total reference posts saved: {post_count}")
print(f"Total reference comments saved: {comment_count}")