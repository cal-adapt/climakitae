# Combining Multiple Techniques

Here's a complete workflow using multiple concepts:

```python
from climakitae import ClimateData

# Workflow: Analyze temperature extremes at warming levels across California
cd = ClimateData(verbosity=-1)

# Step 1: Define regions of interest
regions = {
    "Bay Area": ("San Francisco County", "Alameda County"),
    "Central Valley": ("Fresno County", "Sacramento County"),
    "Southern CA": ("Los Angeles County", "San Diego County")
}

# Step 2: Query for multiple regions at 2°C warming
results = {}

for region_name, counties in regions.items():
    region_data = {}
    
    for county in counties:
        data = (cd
            .catalog("cadcat")
            .activity_id("WRF")
            .institution_id("UCLA")
            .variable_id("t2max")
            .table_id("day")
            .grid_label("d03")
            .processes({
                "warming_level": {
                    "warming_levels": [2.0],
                    "warming_level_window": 10
                },
                "clip": county
            })
            .get())
        
        region_data[county] = data.isel(sim=data["sim"].str.contains("_ssp245_"))
    
    # Combine counties in region
    results[region_name] = region_data

# Step 3: Calculate the mean of the county means
for region_name, region_data in results.items():
    county_means = []
    
    for county, data in region_data.items():
        mean_temp = data["t2max"].mean().compute()
        county_means.append(mean_temp.item())
    
    regional_mean = sum(county_means) / len(county_means)
    print(f"{region_name}: {regional_mean:.1f} K")

# Step 4: Export summary
# (See export section for file writing)
```

---
