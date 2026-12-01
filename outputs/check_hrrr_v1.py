from herbie import Herbie
H = Herbie("2015-06-10 12:00", model="hrrr", product="sfc", fxx=0, verbose=False)
print("source:", H.grib)
inv = H.inventory()
for pat in ["TMP:2 m", "RH:2 m", "DPT:2 m", "UGRD:10 m", "VGRD:10 m", "GUST", "LAND"]:
    m = inv[inv["search_this"].str.contains(pat, regex=False)]
    print(pat, "->", list(m["search_this"])[:3])
H1 = Herbie("2015-06-10 12:00", model="hrrr", product="sfc", fxx=1, verbose=False)
inv1 = H1.inventory()
for pat in ["DSWRF", "APCP"]:
    m = inv1[inv1["search_this"].str.contains(pat, regex=False)]
    print("f01", pat, "->", list(m["search_this"])[:3])
