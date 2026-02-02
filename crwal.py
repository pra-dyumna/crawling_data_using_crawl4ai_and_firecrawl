from firecrawl import Firecrawl
import json
import os
firecrawl = Firecrawl(api_key=os.getenv("FIRECRAWL_API_KEY"))
crawl_result = firecrawl.crawl(
    "https://www.myntra.com/",
    limit=5,
    scrape_options={
       # "formats":["markdown", "links", "images"], 
        "formats":["markdown", "links", "images"],
        "js": True, 
        "max_age": 120
    }
)


crawl_dict = crawl_result.model_dump()



# for page in crawl_dict["data"]:
#     print(f"URL: {page['metadata']}")
#     print(f"Content: {page['markdown']}...")
#     markdown_data = page["markdown"]
#    # print(markdown_data)

#     with open("text_data1.json", "w") as f:
#         json.dump(markdown_data, f)
    

all_data = []
for page in crawl_dict["data"]:
    print(page["metadata"].keys())
    all_data.append({
        "url": page["metadata"]["source_url"],
        "content": page["markdown"]
    })

with open("all_pages9.json", "w", encoding="utf-8") as f:
    json.dump(all_data, f, ensure_ascii=False, indent=2)



# from firecrawl import Firecrawl

# firecrawl = Firecrawl(api_key="fc-ac72c5e9f9c84e4d8be20b14ff80538f")

# docs = firecrawl.crawl(url="https://achintyafinserv.com", limit=10)
# print(docs)

# with open("chunks2.json", "w") as f:
#     json.dump(crawl_dict, f)


# from firecrawl import Firecrawl
# import json

# API_KEY = "fc-ac72c5e9f9c84e4d8be20b14ff80538f"
# TARGET_URL = "https://achintyafinserv.com"

# firecrawl = Firecrawl(api_key=API_KEY)

# formats = [
#     "markdown",
#     "links",
#     "images",
#     "html"
# ]

# response = firecrawl.scrape(
#     url=TARGET_URL,
#     formats=formats
# )

# # 🔍 Debug: full response
# print("FULL RESPONSE:\n")
# print(response.model_dump())

# # ✅ Correct attribute access
# markdown_text = response.markdown
# image_list = response.images
# link_list = response.links

# print("\n---- Extracted TEXT (Markdown) ----")
# print(markdown_text)  # limit output

# # print("\n---- Extracted Image URLs ----")
# # print(image_list)

# # print("\n---- Extracted Link URLs ----")
# # print(link_list)



# with open("text3_data.json", "w") as f:
#     json.dump(markdown_text, f)

# def chunk_text(text, chunk_size=400, overlap=50):
#     chunks = []
#     start = 0

#     while start < len(text):
#         end = start + chunk_size
#         chunk = text[start:end]
#         chunks.append(chunk)
#         start = end - overlap

#     return chunks

# chunks = chunk_text(markdown_text)

# with open("chunks2.json", "w") as f:
#     json.dump(chunks, f)

