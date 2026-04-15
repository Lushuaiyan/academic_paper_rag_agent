import asyncio
from crawlee.crawlers import BeautifulSoupCrawler, BeautifulSoupCrawlingContext
import json
from urllib.parse import urljoin

# 常量
BASE_URL = "https://arxiv.org/"



# 三级主题discipline， field， subfield
def parse_disciplines_to_json(soup):
    """
    Description:
        Extract disciplines, fields, and subfields with their URLs from the arXiv taxonomy page.
    Args:
        soup (BeautifulSoup): Parsed HTML of the arXiv archive page.
    Returns:
        list: A list of dictionaries, each containing a discipline name and its fields.
              Each field includes its name, related URLs, and a list of subfields.
              Returns an empty list if the main content is not found.
    """
    content = soup.select_one("#content")
    if not content:
        return []
    # 获取所有 h2 和 ul
    h2_list = content.select("h2")[:-1]
    ul_list = content.select("ul")[:-1]

    result = []
    for h2, ul in zip(h2_list, ul_list):
        fields = []
        for li in ul.select("li"):
            a_list = li.select("a")
            if len(a_list) < 4:
                continue
            field_name = a_list[0].text.strip()
            field_url = urljoin(BASE_URL, a_list[0].attrs["href"])
            new_url = urljoin(BASE_URL, a_list[1].attrs["href"])
            recent_url = urljoin(BASE_URL, a_list[2].attrs["href"])
            search_url = urljoin(BASE_URL, a_list[3].attrs["href"])
            category_code = search_url.split("/")[-1]
            remain = a_list[4:]
            subfields = []
            start_idx = 0
            if remain:
                if remain[0].text.strip() == "detailed description":
                    start_idx = 1
                for subfield in remain[start_idx:]:
                    subfields.append({
                        "subfield_name": subfield.text.strip(),
                        "subfield_url": urljoin(BASE_URL, subfield.attrs["href"]),
                        "category_code": subfield.attrs["href"].split("/")[-2]
                    })
            fields.append({
                "field_name":field_name,
                "field_url":field_url,
                "new_url":new_url,
                "recent_url":recent_url,
                "search_url":search_url,
                "category_code":category_code,
                "subfields":subfields
            })


        result.append({
            "discipline":h2.text.strip(),
            "fields":fields
        })
    return result


    

async def main():
    crawler = BeautifulSoupCrawler()

    @crawler.router.default_handler
    async def handle_listing(context: BeautifulSoupCrawlingContext):
        data = parse_disciplines_to_json(context.soup)
        for record in data:
            await context.push_data(record)

    
        

    await crawler.run([BASE_URL])
    await crawler.export_data(path="./data/arxiv_router.json", ensure_ascii=False, indent=2)

if __name__ == '__main__':
    asyncio.run(main())