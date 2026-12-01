from herbie import Herbie
for t in ["2015-06-10 12:00", "2016-06-15 12:00", "2016-08-16 12:00", "2016-09-18 12:00", "2017-06-20 12:00"]:
    for src in ["aws", "google", "azure", "pando"]:
        try:
            H = Herbie(t, model="hrrr", product="sfc", fxx=0, priority=[src], verbose=False)
            print(t, src, "FOUND" if H.grib else "missing")
        except Exception as e:
            print(t, src, "error", str(e)[:80])
