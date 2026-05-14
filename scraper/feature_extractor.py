import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

import re
import textstat
import nltk

from collections import Counter
from nltk.corpus import stopwords

# Download stopwords once
nltk.download('stopwords')


# ---------------------------------------------------
# KEYWORD DENSITY FUNCTION
# ---------------------------------------------------

def calculate_keyword_density(text):

    words = text.lower().split()

    total_words = len(words)

    if total_words == 0:
        return 0

    word_counts = Counter(words)

    most_common_word = word_counts.most_common(1)[0][1]

    density = (most_common_word / total_words) * 100

    return round(density, 2)


# ---------------------------------------------------
# MAIN FEATURE EXTRACTION FUNCTION
# ---------------------------------------------------

def extract_features(url):

    try:

        # ---------------------------------------------------
        # REQUEST WEBSITE
        # ---------------------------------------------------

        headers = {
            "User-Agent": (
                "Mozilla/5.0 "
                "(Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 "
                "(KHTML, like Gecko) "
                "Chrome/120.0 Safari/537.36"
            )
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        # Check response status
        if response.status_code != 200:
            print("Failed to access website")
            return None

        # ---------------------------------------------------
        # PARSE HTML
        # ---------------------------------------------------

        html_content = response.text

        soup = BeautifulSoup(
            html_content,
            "html.parser"
        )

        # ---------------------------------------------------
        # TITLE EXTRACTION
        # ---------------------------------------------------

        title = (
            soup.title.string.strip()
            if soup.title and soup.title.string
            else ""
        )

        title_length = len(title)

        # ---------------------------------------------------
        # META DESCRIPTION
        # ---------------------------------------------------

        meta_desc = soup.find(
            "meta",
            attrs={"name": "description"}
        )

        meta_description = (
            meta_desc.get("content").strip()
            if meta_desc and meta_desc.get("content")
            else ""
        )

        meta_description_length = len(
            meta_description
        )

        # ---------------------------------------------------
        # HEADING TAGS
        # ---------------------------------------------------

        h1_tags = soup.find_all("h1")
        h2_tags = soup.find_all("h2")
        h3_tags = soup.find_all("h3")

        h1_count = len(h1_tags)
        h2_count = len(h2_tags)
        h3_count = len(h3_tags)

        # ---------------------------------------------------
        # PARAGRAPH EXTRACTION
        # ---------------------------------------------------

        paragraphs = soup.find_all("p")

        text_content = " ".join(
            [
                p.get_text().strip()
                for p in paragraphs
            ]
        )

        # ---------------------------------------------------
        # CLEAN TEXT
        # ---------------------------------------------------

        clean_text = re.sub(
            r'[^a-zA-Z0-9 ]',
            '',
            text_content
        )

        # ---------------------------------------------------
        # WORD COUNT
        # ---------------------------------------------------

        words = clean_text.split()

        word_count = len(words)

        # ---------------------------------------------------
        # READABILITY SCORE
        # ---------------------------------------------------

        readability_score = (
            textstat.flesch_reading_ease(
                text_content
            )
        )

        # ---------------------------------------------------
        # KEYWORD DENSITY
        # ---------------------------------------------------

        keyword_density = (
            calculate_keyword_density(
                clean_text
            )
        )

        # ---------------------------------------------------
        # IMAGE ANALYSIS
        # ---------------------------------------------------

        images = soup.find_all("img")

        image_count = len(images)

        alt_tag_count = sum(
            1 for img in images
            if img.get("alt")
        )

        # ---------------------------------------------------
        # LINK ANALYSIS
        # ---------------------------------------------------

        links = soup.find_all("a")

        internal_links = 0
        external_links = 0

        domain = urlparse(url).netloc

        for link in links:

            href = link.get("href")

            if href:

                # Internal links
                if (
                    domain in href
                    or href.startswith("/")
                ):
                    internal_links += 1

                # External links
                elif href.startswith("http"):
                    external_links += 1

        # ---------------------------------------------------
        # URL FEATURES
        # ---------------------------------------------------

        url_length = len(url)

        https_status = (
            1 if url.startswith("https")
            else 0
        )

        url_words = url.split("-")

        seo_friendly_url = (
            1 if len(url_words) > 1
            else 0
        )

        # ---------------------------------------------------
        # MOBILE FRIENDLY CHECK
        # ---------------------------------------------------

        viewport = soup.find(
            "meta",
            attrs={"name": "viewport"}
        )

        mobile_friendly = (
            1 if viewport else 0
        )

        # ---------------------------------------------------
        # AVERAGE SENTENCE LENGTH
        # ---------------------------------------------------

        sentences = text_content.split(".")

        sentence_count = len(sentences)

        avg_sentence_length = (
            word_count / sentence_count
            if sentence_count > 0
            else 0
        )

        # ---------------------------------------------------
        # STOPWORD RATIO
        # ---------------------------------------------------

        stop_words = set(
            stopwords.words('english')
        )

        stopword_count = sum(
            1 for word in words
            if word.lower() in stop_words
        )

        stopword_ratio = (
            stopword_count / len(words)
            if len(words) > 0
            else 0
        )

        # ---------------------------------------------------
        # TECHNICAL SEO FEATURES
        # ---------------------------------------------------

        has_favicon = (
            1 if soup.find(
                "link",
                rel=lambda x: x and "icon" in x
            )
            else 0
        )

        canonical_tag = (
            1 if soup.find(
                "link",
                rel="canonical"
            )
            else 0
        )

        # ---------------------------------------------------
        # FINAL FEATURE DICTIONARY
        # ---------------------------------------------------

        features = {

            # Basic SEO
            "title": title,
            "title_length": title_length,

            "meta_description":
            meta_description,

            "meta_description_length":
            meta_description_length,

            # Heading Structure
            "h1_count": h1_count,
            "h2_count": h2_count,
            "h3_count": h3_count,

            # Content
            "word_count": word_count,

            # NLP Features
            "readability_score":
            readability_score,

            "keyword_density":
            keyword_density,

            "avg_sentence_length":
            avg_sentence_length,

            "stopword_ratio":
            round(stopword_ratio, 2),

            # Images
            "image_count": image_count,
            "alt_tag_count":
            alt_tag_count,

            # Links
            "internal_links":
            internal_links,

            "external_links":
            external_links,

            # URL Features
            "url_length": url_length,

            "https_status":
            https_status,

            "seo_friendly_url":
            seo_friendly_url,

            # Mobile SEO
            "mobile_friendly":
            mobile_friendly,

            # Technical SEO
            "has_favicon":
            has_favicon,

            "canonical_tag":
            canonical_tag
        }

        return features

    except Exception as e:

        print("ERROR:", e)

        return None


# ---------------------------------------------------
# TESTING
# ---------------------------------------------------

if __name__ == "__main__":

    website_url = input(
        "Enter Website URL: "
    )

    data = extract_features(
        website_url
    )

    if data:

        print("\nSEO FEATURES EXTRACTED:\n")

        for key, value in data.items():

            print(f"{key} : {value}")

    else:

        print(
            "Feature extraction failed."
        )