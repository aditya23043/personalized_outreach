import os
import requests


def search_prospect(prospect: dict) -> list[dict]:
    """Search indexed public web content. Returns source title, URL and snippet."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set")

    person = prospect["name"]
    role = prospect.get("role", "")
    company = prospect["company"]
    queries = [
        f'"{person}" "{company}"',
        f'"{company}" news funding product launch hiring',
        f'"{company}" {role} interview strategy',
        f'site:{prospect.get("company_url", "").replace("https://", "").replace("http://", "").strip("/") } {company} news',
    ]
    results = []
    seen = set()
    for query in queries:
        if query.endswith("site: "):
            continue
        response = requests.post(
            "https://api.tavily.com/search",
            json={"api_key": api_key, "query": query, "search_depth": "advanced",
                  "max_results": 5, "include_answer": False, "include_raw_content": False},
            timeout=30,
        )
        response.raise_for_status()
        for item in response.json().get("results", []):
            url = item.get("url")
            if url and url not in seen:
                seen.add(url)
                results.append({
                    "title": item.get("title", ""),
                    "url": url,
                    "content": item.get("content", ""),
                    "published_date": item.get("published_date"),
                    "query": query,
                })
    return results[:20]
