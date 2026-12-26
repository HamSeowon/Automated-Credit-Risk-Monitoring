import os
import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

def get_macro(start="2017-01-01"):
    load_dotenv()
    fred = Fred(api_key=os.environ["FRED_API_KEY"])
    unrate = fred.get_series("UNRATE", observation_start=start)
    macro = unrate.resample("MS").mean().to_frame("unrate")
    macro.index = macro.index.strftime("%Y%m")
    return macro

def add_sahm(macro):
    ma3 = macro["unrate"].rolling(3).mean()
    low = ma3.shift(1).rolling(12).min()
    macro["sahm"] = ma3 - low
    macro["sahm_signal"] = macro["sahm"] >= 0.5
    return macro

if __name__ == "__main__":
    macro = add_sahm(get_macro())
    macro.to_csv("results/macro.csv")
    print(macro.loc["201901":"202012"].round(2).to_string())
