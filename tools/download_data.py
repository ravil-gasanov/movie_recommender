import zipfile

import requests


def download_movielens():
    # Download MovieLens 100K dataset
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    zip_path = "data/raw/ml-100k.zip"
    response = requests.get(url)

    with open(zip_path, "wb") as f:
        f.write(response.content)

    print("Download complete!")

    # Extract the zip file
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall("data/raw/")

    print("Done! Dataset extracted to ml-100k/ folder")


if __name__ == "__main__":
    download_movielens()
