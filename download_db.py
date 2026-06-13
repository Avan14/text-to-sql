import urllib.request
import os

url = "https://github.com/lerocha/chinook-database/raw/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"
db_path = "data/chinook.db"

os.makedirs("data", exist_ok=True)

print(f"Downloading Chinook database from {url}...")
urllib.request.urlretrieve(url, db_path)
print(f"Database saved to {db_path}")
