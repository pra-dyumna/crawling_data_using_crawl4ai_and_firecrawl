import asyncio
import json
import os
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy

async def crawl_site_deeply(start_url, max_pages=10):
    # 1. Browser Config: High performance, no images to save memory
    browser_config = BrowserConfig(
        headless=True,
        verbose=True,
        extra_args=["--blink-settings=imagesEnabled=false"]
    )

    # 2. Deep Crawl Strategy: Breadth-First Search (visits all internal links)
    deep_crawl_strategy = BFSDeepCrawlStrategy(
        max_depth=2,           # Level of depth (1 = home, 2 = pages linked from home)
        max_pages=max_pages,   # Stop after this many pages
        include_external=False # Stay only on the same website
    )

    # 3. Crawler Run Config: Correct parameters for content extraction
    run_config = CrawlerRunConfig(
        deep_crawl_strategy=deep_crawl_strategy,
        cache_mode=CacheMode.BYPASS,  # Always get fresh content
        stream=True,                  # Process pages as they are found
        wait_for="css:body",          # Ensure the page content exists
        delay_before_return_html=2.0, # Wait for JS to render text (v0.8.0 param)
        exclude_all_images=True       # Don't waste time on photos
    )

    all_pages_data = []

    async with AsyncWebCrawler(config=browser_config) as crawler:
        print(f"🚀 Starting Deep Crawl on: {start_url}")
        
        # arun handles the deep crawl automatically when strategy is provided
        async for result in await crawler.arun(url=start_url, config=run_config):
            if result.success:
                # Fallback to raw_markdown if fit_markdown is too aggressive
                content = result.markdown.fit_markdown or result.markdown.raw_markdown
                
                print(f"✅ Found: {result.url} | Content Length: {len(content)}")
                
                all_pages_data.append({
                    "url": result.url,
                    "title": result.metadata.get('title', 'No Title'),
                    "content": content
                })
            else:
                print(f"❌ Failed: {result.url}")

    # 4. Save to JSON file
    output_filename = "full_site.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(all_pages_data, f, indent=4, ensure_ascii=False)
    
    print(f"\n✨ FINISHED! Saved {len(all_pages_data)} pages to {output_filename}")

if __name__ == "__main__":
    # Put your URL here and set how many pages you want
    TARGET_URL = "https://thekraftors.com/"
    PAGE_LIMIT = 20 
    
    asyncio.run(crawl_site_deeply(TARGET_URL, PAGE_LIMIT))