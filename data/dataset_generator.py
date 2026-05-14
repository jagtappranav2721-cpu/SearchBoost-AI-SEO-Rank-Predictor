import pandas as pd
import time
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from scraper.feature_extractor import extract_features




urls = [

    "https://www.wikipedia.org",

    "https://www.amazon.com",

    "https://www.medium.com",

    "https://www.github.com",

    "https://www.nytimes.com",

    "https://www.forbes.com",

    "https://www.python.org",

    "https://www.stackoverflow.com",

    "https://www.bbc.com",

    "https://www.coursera.org",

    "https://www.ibm.com",

    "https://www.microsoft.com",

    "https://www.netflix.com",

    "https://www.apple.com",

    "https://www.geeksforgeeks.org"
]


dataset = []


for url in urls:

    print(f"\nExtracting Features From: {url}")

    features = extract_features(url)


    if features:

      
        if (

            features["word_count"] > 1500

            and features["h1_count"] > 0

            and features["https_status"] == 1

            and features["readability_score"] > 50

            and features["mobile_friendly"] == 1
        ):

            features["seo_rank"] = "High"

  
        elif (

            features["word_count"] > 700

            and features["https_status"] == 1
        ):

            features["seo_rank"] = "Medium"

   
        else:

            features["seo_rank"] = "Low"


        dataset.append(features)

        print("Features Added Successfully")

    else:

        print("Feature Extraction Failed")


    time.sleep(2)




df = pd.DataFrame(dataset)



print("\nDATASET PREVIEW:\n")

print(df.head())



df.to_csv(
    "data/seo_dataset.csv",
    index=False
)



print("\nDataset Created Successfully!")

print(
    "\nSaved File: data/seo_dataset.csv"
)

print(
    f"\nTotal Records: {len(df)}"
)