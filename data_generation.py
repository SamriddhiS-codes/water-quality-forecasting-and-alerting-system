import numpy as np
import pandas as pd
import datetime
import os
from PIL import Image, ImageDraw

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

days = 100
dates = [datetime.date.today() - datetime.timedelta(days=i) for i in range(days)]
dates = dates[::-1]  

fecal_baseline = np.random.uniform(50, 200)  
ph_baseline = np.random.uniform(6.8, 7.5)
do_baseline = np.random.uniform(5.5, 8.0)    

base_rain = np.random.poisson(5, days)

sensor = {
    'id': 'sensor_1',
    'lat': 22.57,  
    'lon': 88.36
}

s_bias = np.random.uniform(0.5, 1.5)

rows = []

for i, d in enumerate(dates):
    rain = base_rain[i]
    seasonal = 20 * np.sin(2 * np.pi * (i / 365.0))
    recent_rain = base_rain[max(0, i-3):i+1].sum()
    spike = max(0, recent_rain - 5) * np.random.uniform(1.0, 3.0)
    noise = np.random.normal(0, 10)
    f_val = max(5, fecal_baseline + seasonal + spike + noise + s_bias*50)
    ph_val = ph_baseline - 0.02 * (recent_rain/5.0) + np.random.normal(0, 0.05)
    do_val = max(1.0, do_baseline - 0.05 * (recent_rain/5.0) + np.random.normal(0, 0.2))

    rows.append({
        'date': d,
        'sensor_id': sensor['id'],
        'lat': sensor['lat'],
        'lon': sensor['lon'],
        'rainfall': float(rain),
        'pH': float(round(ph_val, 3)),
        'DO': float(round(do_val, 3)),
        'fecal_coliform': float(round(f_val, 2)),
    })

sat_rows = []
for i, d in enumerate(dates):
    recent_rain = base_rain[max(0, i-4):i+1].sum()
    sat_index = min(1.0, (recent_rain / 30.0) + np.random.normal(0, 0.05))
    sat_index = max(0.0, sat_index)

    size = (120, 60)
    img = Image.new('RGB', size)
    draw = ImageDraw.Draw(img)
    blue = int(200 * (1 - sat_index) + 20 * sat_index)
    red = int(40 * (1 - sat_index) + 180 * sat_index)
    green = int(150 * (1 - sat_index) + 80 * sat_index)
    color = (red, green, blue)
    img_path = os.path.join(OUTPUT_DIR, f'sat_{d}.png')
    draw.rectangle([0, 0, size[0], size[1]], fill=color)
    img.save(img_path)

    sat_rows.append({
        'date': d,
        'sat_index': float(round(sat_index, 3)),
        'sat_image': img_path
    })

sensors_df = pd.DataFrame(rows)
sat_df = pd.DataFrame(sat_rows)

agg = sensors_df.groupby('date').agg({
    'pH': 'mean',
    'DO': 'mean',
    'fecal_coliform': 'mean',
    'rainfall': 'mean'
}).reset_index().rename(columns={
    'pH': 'pH_mean',
    'DO': 'DO_mean',
    'fecal_coliform': 'fecal_mean',
    'rainfall': 'rainfall_mean'
})
fused = agg.merge(sat_df, on='date')
out_path = os.path.join(OUTPUT_DIR, 'fused_data.csv')
fused.to_csv(out_path, index=False)
print("✅ Data generation complete. Saved fused data to:", out_path)