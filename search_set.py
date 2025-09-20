import os
from config import reddit_data_dir, log_dir, get_reddit_instance
reddit = get_reddit_instance()
subreddit = reddit.subreddit('RedPillWomen')

# Define directories to save posts and comments
search_path = os.path.join(reddit_data_dir, "search_set")
os.makedirs(search_path, exist_ok=True)

# ----------------------------
# Search Set: most recent 1000 posts (minus those <10 characters) and its comments
# ----------------------------
search_count = 0
search_comment_count = 0

# Fetch as many new posts as possible
for post in subreddit.new(limit=None):
    post_text = post.title + "\n\n" + post.selftext
    if len(post_text.lower()) < 10:
            continue

    # Fetch all comments
    post.comments.replace_more(limit=0)
    comment_texts = []
    for comment in post.comments.list():
        if len(comment.body.strip()) < 10:
            continue
        comment_texts.append(comment.body.strip())

    # Save post
    search_count += 1
    post_filename = f'search_post_{search_count}.txt'
    with open(os.path.join(search_path, post_filename), 'w', encoding='utf-8') as f:
        f.write(post_text.strip())
    print(f"Saved {post_filename}")

    # Save comments
    for i, comment_text in enumerate(comment_texts, start=1):
        comment_filename = f'search_post_{search_count}_comment_{i}.txt'
        with open(os.path.join(search_path, comment_filename), 'w', encoding='utf-8') as cf:
            cf.write(comment_text)
        print(f"Saved {comment_filename}")
        search_comment_count += 1

# Log
log_path = os.path.join(log_dir, "search_set_log.txt")
with open(log_path, 'w', encoding='utf-8') as log_file:
    log_file.write(f"Total search posts saved: {search_count}\n")
    log_file.write(f"Total search comments saved: {search_comment_count}\n")

print(f"Total search posts saved: {search_count}")
print(f"Total search comments saved: {search_comment_count}")