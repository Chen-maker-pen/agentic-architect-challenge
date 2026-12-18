"""THE ORIGINAL (BROKEN) SCRIPT, kept for comparison. Do not use.

This is the kind of script the assessment describes: it works on a simple
static page but fails on complex pages or long content. Problems are marked
with "# PROBLEM n" and explained in docs/PART2_BOTTLENECK.md. The fixed
version lives in fetcher.py, extractor.py, summarizer.py and guardrail.py.
"""

import sys

import requests
from bs4 import BeautifulSoup
from google import genai


def scrape(url):
    html = requests.get(url).text            # PROBLEM 1: no timeout, retries, status check,
                                             #   user agent or size limit. Hangs or crashes.
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text()                   # PROBLEM 2: returns ALL text: scripts, styles,
                                             #   menus, cookie banners, footers. Noise often
                                             #   outweighs the article.
                                             # PROBLEM 3: JavaScript-rendered pages (React,
                                             #   Next.js...) arrive as an empty shell, so the
                                             #   "content" is "Please enable JavaScript".


def summarize(text):
    client = genai.Client()
    prompt = "Summarize this:\n" + text      # PROBLEM 4 (THE BOTTLENECK): the whole page goes
                                             #   into ONE prompt. Long pages exceed the context
                                             #   window or get very slow/expensive, and the
                                             #   middle of long inputs is summarised poorly.
    resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return resp.text                         # PROBLEM 5: no length limit or check: the
                                             #   "summary" can be longer than the page.
                                             # PROBLEM 6: no error handling: a 429 or a
                                             #   timeout from the API kills the run.


if __name__ == "__main__":
    print(summarize(scrape(sys.argv[1])))
