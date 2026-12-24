import hopsworks
from dotenv import load_dotenv

load_dotenv()
fs = hopsworks.login().get_feature_store()

fg = fs.get_feature_group("weather_hourly", version=2)
fv = fs.get_or_create_feature_view(
    name="weather_forecast_fv",
    version=1,
    query=fg.select_all(),
)

df = fv.get_batch_data()
print(df.shape)
print(df["time"].min(), df["time"].max())