import os, hopsworks
from dotenv import load_dotenv

load_dotenv()
project = hopsworks.login(
    host=os.environ["HOPSWORKS_HOST"],
    api_key_value=os.environ["HOPSWORKS_API_KEY"],
)
print("Connected to:", project.name)
project.get_feature_store()
print("Feature store OK")