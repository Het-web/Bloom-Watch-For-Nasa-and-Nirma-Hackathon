import os
import rasterio
import pandas as pd

folder = r"C:\Users\hetbp\bloomwatch_project\data\MOD09A1_500m"
data = []

for file in os.listdir(folder):
    if file.endswith(".tif"):
        path = os.path.join(folder, file)
        with rasterio.open(path) as src:
            bounds = src.bounds
            meta = {
                "filename": file,
                "width": src.width,
                "height": src.height,
                "crs": str(src.crs),
                "transform": str(src.transform),
                "count": src.count,
                "driver": src.driver,
                "minx": bounds.left,
                "miny": bounds.bottom,
                "maxx": bounds.right,
                "maxy": bounds.top
            }
            data.append(meta)

df = pd.DataFrame(data)
csv_path = os.path.join(folder, "tif_metadata.csv")
df.to_csv(csv_path, index=False)
print("Metadata saved to", csv_path)