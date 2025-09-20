import praw

# Directories
reddit_data_dir = '/define/directory/here/'
topics_output_dir = '/define/directory/here/'
log_dir = '/define/directory/here/'

# Reddit client
def get_reddit_instance():
    reddit = praw.Reddit(
        client_id = "M4e_OyHLH9ghM-DYWUdInA",
        client_secret = "lrtQ1pSEMH9R61IVKE1nqLq0FaP5Sg",
        user_agent = "digital_nomadism by u/til_studie_brug"
    )
    return reddit

search_terms = [
    "advice", "attract man", "attract men", "bf", "boyfriend", "gender roles", "high value man", "hvm", "husband", 
    "long term relationship", "ltr", "negotiate", "negotiation", "race", "strategy", "strategies", "vet", "vetting"
]

query = " OR ".join(search_terms)