# import re

# def clean_content_text(text: str) -> str:
#     if not text:
#         return ""

#     # Remove image markdown ![](url)
#     text = re.sub(r'!\[.*?\]\(.*?\)', ' ', text)
#     # Remove ALL URLs
#     text = re.sub(r'http[s]?://\S+', ' ', text)
#     # Remove sitemap timestamps & numbers
#     text = re.sub(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00', ' ', text)
#     # Remove UI junk
#     junk_phrases = [
#         "Skip to content",
#         "Scroll to Top",
#         "Back to Home",
#         "Available",
#         "Please Enter Your Requirements",
#         "404 - Page Not Found",
#         "Sorry, the page you are looking for could not be found"
#     ]

#     for phrase in junk_phrases:
#         text = text.replace(phrase, " ")

#     # Remove symbols
#     text = re.sub(r'[×•#*_=\|]', ' ', text)

#     # Normalize spaces
#     text = re.sub(r'\s+', ' ', text).strip()

#     return text


# def clean_crawled_json(data: list) -> list:
#     cleaned_data = []

#     for item in data:
#         url = item.get("url", "")
#         content = item.get("content", "")

#         # Skip sitemap and broken pages
#         if "sitemap.xml" in url or "404" in content:
#             continue

#         cleaned_text = clean_content_text(content)

#         # Skip very small content
#         if len(cleaned_text) < 200:
#             continue

#         cleaned_data.append({
#             "url": url,
#             "content": cleaned_text
#         })

#     return cleaned_data





import re

def final_clean_content(text: str) -> str:
    if not text:
        return ""

    # 1. Remove image markdown
    text = re.sub(r'!\[.*?\]\(.*?\)', ' ', text)

    # 2. Remove ALL URLs
    text = re.sub(r'http[s]?://\S+', ' ', text)

    # 3. Remove broken markdown links [text]( )
    text = re.sub(r'\[[^\]]*\]\([^\)]*\)', ' ', text)

    # 4. Remove leftover brackets
    text = re.sub(r'[\[\]\(\)]', ' ', text)

    # 5. Remove author / blog metadata
    metadata_patterns = [
        r'Posted by.*?\d{4}',
        r'Post Views:\d+',
        r'Last updated on.*?\d{4}',
        r'No Comments',
        r'View All Posts',
        r'Post navigation',
        r'Previous Post.*',
        r'Next Post.*',
        r'Leave a Reply.*',
        r'Cancel reply',
        r'Save my name.*'
    ]

    for pattern in metadata_patterns:
        text = re.sub(pattern, ' ', text, flags=re.IGNORECASE)

    # 6. Remove chatbot & UI noise
    ui_phrases = [
        "How can I help you today",
        "Added to cart",
        "Loading",
        "Get in touch",
        "Trusted by global brands",
        "Need assistance",
        "Drag",
        "Explide"
    ]

    for phrase in ui_phrases:
        text = text.replace(phrase, " ")

    # 7. Remove excessive symbols
    text = re.sub(r'[×•#*_=\|Δ]', ' ', text)

    # 8. Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text



def clean_json_documents(data: list) -> list:
    cleaned = []

    for item in data:
        url = item.get("url", "")
        content = item.get("content", "")

        # Skip useless pages
        if "tag/" in url or "sitemap" in url:
            continue

        cleaned_text = final_clean_content(content)

        # Remove very small junk
        if len(cleaned_text) < 300:
            continue

        cleaned.append({
            "url": url,
            "content": cleaned_text
        })

    return cleaned


import json

# Load raw crawl JSON
with open("all_pages2.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

cleaned_data = clean_json_documents(raw_data)

# Save cleaned JSON
with open("cleaned_crawl1.json", "w", encoding="utf-8") as f:
    json.dump(cleaned_data, f, indent=2, ensure_ascii=False)

print(f"Cleaned {len(cleaned_data)} documents")



